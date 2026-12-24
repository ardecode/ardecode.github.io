---
layout: post
title: "The KV Cache Wall, Part 1: I Halved the KV Cache. Decode Got Twice as Slow."
date: 2026-12-18
categories: [LLM, Inference, llama.cpp]
kv_part: 1
kv_label: "Why a smaller KV cache made decode slower"
excerpt: "I cut the size of the KV cache roughly in half. Decode got twice as slow."
search_title: "Why q8_0 KV cache slowed llama.cpp CPU inference"
description: "At 16K, switching from f16 to q8_0 cut decode from 16.4 to 8.2 tokens/s. I traced the difference to how llama.cpp divides the work."
image: "/assets/img/share/kv-cache-wall-cpu.png"
image_alt: "16.4 → 8.2 · Tokens/s after I switched to an 8-bit cache"
read_next: ["life-of-a-token", "vllm-cpu-inference-granite-rapids"]
last_modified_at: "2026-12-24T12:55:00-08:00"
---

{% include kv-series.html %}

**I cut the size of the KV cache roughly in half. Decode got twice as slow.**

My first run was on a 32-core Xeon. One sequence, 16K context, Qwen2.5-7B in llama.cpp. With an f16 KV cache I got 16.4 tokens/s. I changed the cache to q8_0 and got 8.2.

That surprised me. I was expecting to run into a memory bandwidth limit. Reading fewer bytes should help.

And I was reading quite a bit less. 32 numbers take 64 bytes in f16. With q8_0 I need 32 bytes for the numbers and another 2 for the scale. So 64 bytes came down to 34.

## The KV cache wall

Say you've given the model a 32K prompt. To generate the next token, each attention layer goes through the keys and values for all 32K tokens. You keep these around so you don't have to compute them again. That's the KV cache.

Qwen2.5-7B has 28 layers, 4 KV heads per layer and 128 numbers per head for the key and another 128 for the value. At 2 bytes each, that's 28 x 4 x 128 x 2 x 2 = 57,344 bytes per token.

So one sequence of 32K tokens takes 1.88 GB. Run 16 of them together and you're reading 30 GB of KV cache to generate one more token per sequence. The weights are 8.1 GB and I can use the same weights for all 16 sequences.

At short context I spend most of my time reading the weights. Keep increasing the context and pretty soon how fast I can read the KV cache decides how fast I can decode.

That's what I call the KV cache wall.

## Was I spending all that time dequantizing the cache?

I tried bf16. Same size as f16 and no 8-bit rows to dequantize.

For this and the rest of the runs I moved to a bare-metal Xeon 8488C on AWS (m7i.metal-24xl). 48 cores on one NUMA node, one thread pinned to each core. Same Qwen2.5-7B-Instruct, Q8_0 weights, one sequence at 16K. I used llama.cpp at `9a576d607`.

Here's what I got on that box before I changed the code.

| KV cache | Decode, tokens/s |
|---|---:|
| f16 | 18.4 |
| q8_0 | 8.4 |
| bf16 | 8.2 |

bf16 was just as slow.

So I went looking for what those two had in common in llama.cpp.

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

Look at `kv_is_f32_or_f16`. That rules out both bf16 and q8_0. And `neq3 == 1` rules out several separate cache streams even with f16.

llama.cpp already has a fast path for decode. Split the history across threads, have each thread do attention on its part and merge the results at the end.

Qwen2.5-7B has 28 query heads but only 4 KV heads. Every 7 query heads use the same keys and values. That's grouped-query attention.

With an 8-bit cache the original code gives each thread a whole query head. That thread goes through all 16K tokens for that head.

28 heads. 48 threads. That leaves 20 threads with no head to work on.

Here's the condition I used for Fix A, leaving out the switch I use to go back to the original code.

```cpp
const bool use_split_kv_path =
    !use_ref && !kv_rows && neq1 == 1 &&
    (k->type == v->type) &&
    q->type == GGML_TYPE_F32 && nek1 >= 512;
```

I still want one f32 query token per stream, matching K and V types and at least 512 cached tokens. I also had to make room for the partial results from all the streams and put each result back in the right place. About 35 lines changed in all.

Here's what that did to decode.

| KV cache, 1 x 16K | Original, tokens/s | Fix A, tokens/s |
|---|---:|---:|
| q8_0 | 8.4 | 17.3 |
| bf16 | 8.2 | 17.5 |

I hadn't changed how llama.cpp did the math on an 8-bit row. All I changed was who did the work.

## Was it just the 20 idle threads?

I timed attention on its own across all 28 layers. With the 8-bit cache it went from 81.35 ms to 17.08 ms. That's 4.76x.

Wait a minute. Say all 48 threads do as much work per second as each of the 28 was doing earlier. That's 48/28 = 1.71x.

So I ran it with exactly 28 threads. One thread per head.

## Same 28 threads, same amount of work

This time I kept the amount of work fixed and changed which thread did it.

I divided the 16K tokens into 128 ranges of 128 tokens each. For every layer I now have 28 heads x 128 ranges = 3,584 pieces of work. Same computation for each piece, same code to put the results back together.

I tried two ways of handing them out.

1. Give a thread one query head. It does all 128 ranges for that head.
2. Give a thread 4 or 5 ranges. It does all 28 query heads for those ranges.

![Each square is the same piece of attention work. A thread gets a row in the first case and a set of columns in the second.](/assets/img/kv-cache-wall/thread-ranges.svg)

All 28 threads have work in both cases. I ran this comparison on a second Xeon of the same type. Five runs each. I collected the hardware counters separately.

| Per attention step | One head per thread | Ranges per thread |
|---|---:|---:|
| Time | 82.98 ms | 28.13 ms |
| L2 misses | 181.53 million | 11.55 million |
| DRAM reads | 511 MB | 428 MB |

**2.95x faster.** The instruction counts were within 1% of each other.

Look at the L2 misses.

## How much fits in L2?

Each core on this Xeon has 2 MiB of L2. For one KV head, the keys and values for 16K tokens take 4.25 MiB per layer with q8_0.

But 128 tokens for all 4 KV heads take just 136 KiB.

And 7 query heads use the same KV head. So when I finish using a row for one query head, the next head that needs it runs on the same core. There's a pretty good chance the row is still in L2.

That's my read of the counters. L2 misses fell 94%. Reads from DRAM fell only 16%.

I also tried increasing the range from 128 to 4,096 tokens. That's 4.25 MiB again and now I have only 4 ranges to hand out to 28 threads. Attention took 167.9 ms. Giving each thread a whole head took 82.9 ms.

Twice as slow again.

## Several sequences with f16

For one sequence f16 already took the split path. Give it several sequences and it didn't.

At 16 sequences of 32K tokens each, I have 16 x 28 = 448 query heads to hand out. Plenty of work for 48 threads. Fix A still took f16 attention from 1,492 ms to 500 ms.

For these runs I used one cache stream per sequence (`-no-kvu`). The unified cache that `llama-server` uses by default takes a different path. [Here's the change I proposed to llama.cpp](https://github.com/ggml-org/llama.cpp/pull/35106).

I also ran vLLM's CPU attention kernel on the same machine. Same 16 sequences, same 32K context, same f16 cache.

177 ms.

[I still had 323 ms to account for.]({% post_url 2026-12-20-kv-cache-wall-cpu-part-2 %})

{% include kv-links.html %}
