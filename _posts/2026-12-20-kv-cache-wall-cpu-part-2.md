---
layout: post
title: "The KV Cache Wall, Part 2: Closing an 8.4x Gap Between llama.cpp and vLLM"
date: 2026-12-20
categories: [LLM, Inference, llama.cpp]
kv_part: 2
kv_label: "Closing the gap with vLLM"
excerpt: "1,492 ms in llama.cpp. 177 ms in vLLM. Both doing f16 attention."
search_title: "Optimizing llama.cpp CPU attention against vLLM on Xeon"
description: "I got f16 attention from 1,492 ms down to 183 ms on a 48-core Xeon. vLLM took 177 ms on the same 16 sequences of 32K tokens."
image: "/assets/img/share/kv-cache-wall-cpu-part-2.png"
image_alt: "1,492 → 183 ms · CPU attention in llama.cpp at 16 × 32K"
read_next: ["vllm-cpu-inference-granite-rapids", "hugepages-cpu-inference"]
last_modified_at: "2026-12-24T12:55:00-08:00"
---

{% include kv-series.html %}

1,492 ms in llama.cpp. 177 ms in vLLM. Both doing f16 attention.

Same 48-core Xeon 8488C, same 16 sequences of 32K tokens each, same 30 GB of f16 KV cache. I called the CPU attention kernels in llama.cpp and vLLM (v0.35.0) directly and timed all 28 layers of Qwen2.5-7B. Five runs each.

In [Part 1]({% post_url 2026-12-18-kv-cache-wall-cpu %}) I changed how llama.cpp splits the work across threads. That got me down to 500 ms.

The first thing I checked was AMX. vLLM uses it for bf16. Both numbers above are for f16.

## How many times do I read the same row?

Qwen2.5-7B has 28 query heads and 4 KV heads. So 7 query heads use the same keys and values.

Think about this. If I have 30 GB of keys and values and I go through each row 7 times, am I reading 210 GB from DRAM?

I had memory-controller counters for two smaller f16 runs, 1 x 16K and 4 x 8K. So I checked those.

At 4 x 8K the cache is 1.88 GB. If I went to DRAM 7 times I'd have read a little over 13 GB per step. The original code read about 1.94 GB.

On both workloads the amount of data read from DRAM was within 4% of the size of the KV cache. My read is that most of the repeated loads were hitting in cache. I didn't collect those counters for the 30 GB run.

But say I get the row out of L2. I still have to convert it from f16 to f32. And when I get to the second query head I load the same row and convert it all over again.

Why am I converting it 7 times?

## Fix B

With Fix A, the same thread already handles all 7 heads for its range of tokens.

So I turned the loop around. Take 32 rows of keys and values, convert them to f32, use them for all 7 query heads and then go on to the next 32 rows. Each head still computes its own scores and keeps its own running softmax.

Here's what I changed. This is pseudocode for the keys of one KV head. I did the same thing for the values.

```
# Fix A
for head in query_heads:              # 7 heads
    for row in keys:
        score(head, to_f32(row))

# Fix A + B
for tile in tiles(keys, 32):
    rows = to_f32(tile)               # once for all 7
    for head in query_heads:
        score(head, rows)
```

That's [Fix B](https://github.com/ggml-org/llama.cpp/pull/35128).

![Before Fix B each query head converts the same K and V rows. With Fix B all 7 query heads use one converted tile.](/assets/img/kv-cache-wall/gqa-fix-b.svg)

I wanted to separate the gain from working on 32 rows at a time from the gain from sharing the conversion.

I ran the new loop with one query head at a time, so each head still had to do its own conversion.

| 16 x 32K, f16 | Attention time |
|---|---:|
| Fix A | 499.60 ms |
| New loop, one head at a time | 473.64 ms |
| New loop, 7 heads together | 229.51 ms |

Changing the loop saved me 26 ms. Doing the 7 heads together saved me another 244 ms.

I was still about 53 ms behind vLLM.

## Getting rid of the temporary buffers

Say I convert one tile. That's 32 rows x 128 numbers x 4 bytes for the keys. 16 KiB. Another 16 KiB for the values.

I just went to some trouble to make sure I convert each row only once. Now I write the converted numbers to a temporary buffer and read them back to do the math.

So I tried skipping the buffer. I loaded part of a key into a vector register, converted it and used it against all 7 queries while I still had it in the register. I also prefetched the next tile.

Here's the part that changed, again in pseudocode. A 128-number key takes several loads.

```
for row in keys:
    dot = zeros(7)
    for offset in range(0, 128, 16):
        k = load_and_convert_16(row, offset)
        for head in query_heads:
            dot[head] += dot16(query[head][offset:offset+16], k)
```

I reran the version with the temporary buffers alongside this one, alternating which one went first. Five pairs of runs.

| Where I put the converted data | Attention time |
|---|---:|
| Temporary buffers | 225.18 ms |
| Registers | 183.05 ms |

That's 42.13 ms saved. The 95% confidence interval on the saving was ±0.87 ms. I changed how I did the math for the group and added prefetching in the same run, so I can't tell you how much of the 42 ms was just the temporary buffers.

![Time for f16 attention across 28 layers falls from 1,492 to 500 to 230 to 183 ms. vLLM takes 177 ms.](/assets/img/kv-cache-wall/attention-time.svg)

## So did I catch up with vLLM?

At 16 x 32K, I'm about 6 ms behind. At 4 x 8K I still take about 20% longer. And if I let vLLM use bf16 with AMX, it gets through 16 x 32K in about 131 ms.

## Effective KV bandwidth

I find it easier to look at this in GB/s. Take the size of the cache and divide by the time for attention. For the register version that's 30.06 GB / 0.183 seconds, or about 164 GB/s.

![Effective KV bandwidth at 16 x 32K goes from 20.2 to 164.2 GB/s. vLLM f16 gets 169.8 GB/s. A streaming read gets 241 GB/s.](/assets/img/kv-cache-wall/bandwidth.svg)

The dotted line is what I measured just reading memory on this box. At 241 GB/s it would take about 125 ms to read the cache once.

If I halve the time to go through the cache, my effective bandwidth doubles even if the memory controller reads exactly the same number of bytes. It includes the time I spend converting rows, doing the math and waiting for other threads.

## How much faster is decode?

Back to llama.cpp. I put the weights back in and timed a complete decode step. Qwen2.5-7B-Instruct, Q8_0 weights, f16 cache, one cache stream per sequence. All numbers below are ms per step. This comparison stops at Fix B, with the temporary buffers.

| Sequences x context | Original | Fix A | A+B |
|---|---:|---:|---:|
| 1 x 32K | 78.38 | 80.16 | 53.72 |
| 4 x 8K | 125.83 | 81.18 | 55.43 |
| 4 x 32K | 388.84 | 197.07 | 96.35 |
| 16 x 32K | 1,432.13 | 696.02 | 261.34 |

Wait. I just said attention alone took 1,492 ms. How did the whole decode step finish in 1,432 ms?

I timed the attention calls inside llama.cpp. 1,381 ms. With Fix A it went the other way. 500 ms by itself and 649 ms inside the model. So if I went by the kernel timings I'd say Fix A made attention 2.99x faster. Inside the model it was 2.13x.

I wanted to see how far off I could be. More on that in Part 3.

One other thing in that table. Look at the first two rows. Exactly the same number of cached tokens, 32,768. Exactly the same amount of KV cache, 1.88 GB.

Split that one sequence into four and the original code takes another 47 ms per step. With both fixes the difference is less than 2 ms.

And at 16 x 32K, 1,432 ms to 261 ms is **5.48x faster decode**. I still read every row. Splitting the work changes the order of floating-point additions, so the last few bits can differ.

The original and both fixes passed all 6,231 flash-attention reference cases in that build. I also broke the grouped code on purpose. 402 tests failed. The register version passed all 6,410 cases in its build.

## What about the 42 ms?

I reran the two versions together. This time the version with temporary buffers took 268.24 ms per step, up a little from the 261.34 ms in the earlier run. The register version took 222.37 ms.

So the benchmark said I'd save 42 ms. I saved 46 ms on the whole step.

That was close enough for me to try the same benchmark on the two cache formats I started with, f16 and q8_0.

[It gave me the wrong answer 20 times in a row.]({% post_url 2026-12-24-kv-cache-wall-cpu-part-3 %})

{% include kv-links.html %}
