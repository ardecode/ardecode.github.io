---
layout: post
title: "The KV Cache Wall, Part 1: I Halved the KV Cache. Decode Got Twice as Slow."
date: 2026-12-18
categories: [LLM, Inference, llama.cpp]
kv_part: 1
kv_label: "Why a smaller KV cache made decode slower"
search_title: "Why q8_0 KV cache slowed llama.cpp CPU inference"
description: "At 16K, switching from f16 to q8_0 cut decode from 16.4 to 8.2 tokens/s. I traced the difference to how llama.cpp divides the work."
image: "/assets/img/share/kv-cache-wall-cpu.png"
image_alt: "16.4 → 8.2 · Tokens/s after I switched to an 8-bit cache"
read_next: ["life-of-a-token", "vllm-cpu-inference-granite-rapids"]
last_modified_at: "2026-12-24T12:55:00-08:00"
excerpt: "I was getting 16.4 tokens/s in llama.cpp with an f16 KV cache. Switching to q8_0 roughly halved the cache size and dropped throughput to 8.2 tokens/s."
---

{% include kv-series.html %}

I was getting 16.4 tokens/s running Qwen2.5-7B in llama.cpp on a 32-core Xeon with an f16 KV cache. I had one sequence at 16K context and was expecting memory bandwidth to limit how fast I could generate tokens, so I switched the KV cache from 16-bit floating point (f16) to llama.cpp's 8-bit format (q8_0).

For every 32 numbers I now had to read 32 bytes of data and another 2 bytes for the scale, bringing the total down from 64 bytes to 34. My decode throughput dropped to 8.2 tokens/s, **half of what I was getting with f16**.

## The KV cache wall

When I give the model a 32K prompt, it computes the keys and values for all 32K tokens at each attention layer. llama.cpp caches these so it can reuse them while generating the response. I save the computation, but I still have to go through the entire history for every token I generate.

Qwen2.5-7B has 28 layers, 4 KV heads per layer and 128 numbers per head for the key and another 128 for the value. At 2 bytes each, that's 28 x 4 x 128 x 2 x 2 = 57,344 bytes per token.

At 32K context this works out to 1.88 GB for one sequence. If I batch 16 such sequences together, I can reuse the same 8.1 GB of weights across all 16, but each sequence has its own history. I now have to go through 30 GB of KV cache to generate one more token per sequence.

At short contexts I spend most of my time reading the weights. As I increase the context length, the rate at which I can process the KV cache starts to limit decode throughput. This is what I mean by the KV cache wall.

## Was I spending all that time dequantizing the cache?

I included bf16 in the comparison since it takes up as much space as f16 and doesn't require dequantizing 8-bit rows. If dequantization accounted for the slowdown, I'd expect bf16 to perform closer to f16.

For this comparison and the remaining experiments I used a bare-metal Xeon 8488C on AWS (m7i.metal-24xl), pinning one thread to each of the 48 cores on one NUMA node. I ran Qwen2.5-7B-Instruct with Q8_0 weights and one sequence at 16K context on llama.cpp commit `9a576d607`. These are the results before I made any changes to llama.cpp.

| KV cache | Decode, tokens/s |
|---|---:|
| f16 | 18.4 |
| q8_0 | 8.4 |
| bf16 | 8.2 |

bf16 was about as slow as q8_0, so I went through the CPU attention code to see what the two formats had in common.

## One if condition

Here's the [code in ops.cpp](https://github.com/ggml-org/llama.cpp/blob/9a576d6078994d9aa1af51e33daaa3bba677a5b2/ggml/src/ggml-cpu/ops.cpp#L9669-L9673). I've split the lines to make them easier to read.

```cpp
const bool kv_is_f32_or_f16 =
    (k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_F16);
const bool use_split_kv_path =
    !use_ref && !kv_rows && (neq1 == 1 && neq3 == 1) &&
    kv_is_f32_or_f16 && (k->type == v->type) &&
    q->type == GGML_TYPE_F32 && nek1 >= 512;
```

For decode, llama.cpp can split the history across threads, compute attention independently on each range of tokens and merge the partial results. The check for `kv_is_f32_or_f16` excludes both bf16 and q8_0 from this path. With `neq3 == 1`, even f16 gets excluded when I use multiple cache streams.

Qwen2.5-7B uses grouped-query attention with 28 query heads and 4 KV heads, so every 7 query heads share the same keys and values. With an 8-bit cache, llama.cpp assigned an entire query head to a thread, which then went through all 16K tokens for that head. With only 28 heads to distribute across 48 threads, I had 20 idle threads.

I changed the condition so llama.cpp could split the history across threads for bf16 and q8_0 as well as for multiple cache streams. I'll refer to this change as Fix A. I've left out the switch I used to go back to the original code.

```cpp
const bool use_split_kv_path =
    !use_ref && !kv_rows && neq1 == 1 &&
    (k->type == v->type) &&
    q->type == GGML_TYPE_F32 && nek1 >= 512;
```

I kept the requirements for one f32 query token per stream, matching K and V types and at least 512 cached tokens. Including the changes to allocate space for partial results across streams and write them back to the right locations, Fix A came to about 35 lines of code.

| KV cache, 1 x 16K | Original, tokens/s | Fix A, tokens/s |
|---|---:|---:|
| q8_0 | 8.4 | 17.3 |
| bf16 | 8.2 | 17.5 |

I got this improvement without changing any of the arithmetic on an 8-bit row, which made it fairly easy to check how much of it I could attribute to the additional threads.

## Was it just the 20 idle threads?

If the improvement came entirely from utilizing the 20 idle threads, I'd expect a speedup of 48/28 = 1.71x, assuming each thread continued to process the same amount of work per second. When I timed 8-bit attention in isolation across all 28 layers, the time went from 81.35 ms to 17.08 ms, a **4.76x speedup**.

To isolate the effect of work assignment, I repeated the experiment with 28 threads, one per query head, so both implementations had the same number of active threads.

## Same 28 threads, same amount of work

I divided the 16K tokens into 128 ranges of 128 tokens each. This gave me 28 heads x 128 ranges = 3,584 pieces of work per layer. I used the same code to compute and merge the partial results in both cases and changed only how I assigned the work.

1. Give a thread one query head. It does all 128 ranges for that head.
2. Give a thread 4 or 5 ranges. It does all 28 query heads for those ranges.

![Each square is the same piece of attention work. A thread gets a row in the first case and a set of columns in the second.](/assets/img/kv-cache-wall/thread-ranges.svg)

I ran each version five times on a second Xeon of the same type with all 28 threads active and collected the hardware counters in separate runs.

| Per attention step | One head per thread | Ranges per thread |
|---|---:|---:|
| Time | 82.98 ms | 28.13 ms |
| L2 misses | 181.53 million | 11.55 million |
| DRAM reads | 511 MB | 428 MB |

Assigning work by token range was **2.95x faster** even though the instruction counts were within 1% of each other. The largest difference I saw in the counters was in L2 misses.

## How much fits in L2?

Each core on this Xeon has 2 MiB of L2. With q8_0, the keys and values for a single KV head at 16K take up 4.25 MiB per layer. When I assign work by range, the same core goes through 128 tokens for all 4 KV heads, which takes up only 136 KiB.

This also puts the 7 query heads that use a given row on the same core. By the time the next query head needs the row, I'd expect it to still be in L2. That's consistent with what I measured. L2 misses dropped by 94%, whereas reads from DRAM dropped by only 16%.

Increasing the range from 128 to 4,096 tokens brought the working set back up to 4.25 MiB and left me with only 4 ranges to distribute across 28 threads. Attention now took 167.9 ms, twice the 82.9 ms I measured assigning a whole head to each thread.

## Several sequences with f16

With f16, llama.cpp already split the history for a single sequence. At 16 sequences of 32K tokens each, it assigned work by head, giving me 16 x 28 = 448 query heads to distribute across 48 threads. Even with enough work to keep all the threads busy, Fix A brought f16 attention time down from 1,492 ms to 500 ms.

For these runs I used one cache stream per sequence (`-no-kvu`). The unified cache that `llama-server` uses by default takes a different path. [Here's the change I proposed to llama.cpp](https://github.com/ggml-org/llama.cpp/pull/35106).

I then ran vLLM's CPU attention kernel on the same machine with the same 16 sequences at 32K and an f16 cache. It took 177 ms. In [Part 2]({% post_url 2026-12-20-kv-cache-wall-cpu-part-2 %}) I look at where the remaining 323 ms went.

{% include kv-links.html %}
