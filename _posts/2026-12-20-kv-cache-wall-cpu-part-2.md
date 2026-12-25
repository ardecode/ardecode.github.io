---
layout: post
title: "The KV Cache Wall, Part 2: Closing an 8.4x Gap Between llama.cpp and vLLM"
date: 2026-12-20
categories: [LLM, Inference, llama.cpp]
kv_part: 2
kv_label: "Closing the gap with vLLM"
search_title: "Optimizing llama.cpp CPU attention against vLLM on Xeon"
description: "I got f16 attention from 1,492 ms down to 183 ms on a 48-core Xeon. vLLM took 177 ms on the same 16 sequences of 32K tokens."
image: "/assets/img/share/kv-cache-wall-cpu-part-2.png"
image_alt: "1,492 → 183 ms · CPU attention in llama.cpp at 16 × 32K"
read_next: ["vllm-cpu-inference-granite-rapids", "hugepages-cpu-inference"]
last_modified_at: "2026-12-24T12:55:00-08:00"
excerpt: "I timed f16 attention across all 28 layers of Qwen2.5-7B on the same Xeon and measured 1,492 ms in llama.cpp and 177 ms in vLLM."
---

{% include kv-series.html %}

I timed f16 attention across all 28 layers of Qwen2.5-7B on a 48-core Xeon 8488C. With 16 sequences at 32K context each, llama.cpp took 1,492 ms and vLLM took 177 ms. The change I made to work assignment in [Part 1]({% post_url 2026-12-18-kv-cache-wall-cpu %}) brought llama.cpp down to 500 ms.

I called the CPU attention kernels in llama.cpp and vLLM (v0.35.0) directly, running each five times with 30 GB of f16 KV cache. I initially checked whether Intel AMX accounted for the difference. vLLM uses AMX for bf16 and I was already getting 177 ms with f16.

## How many times do I read the same row?

With 28 query heads and 4 KV heads in Qwen2.5-7B, I use each row of keys and values 7 times. If each of those loads went to DRAM, I'd be reading 210 GB per step for a 30 GB cache.

I had memory-controller counters for two smaller f16 workloads, 1 x 16K and 4 x 8K. At 4 x 8K, reading the 1.88 GB cache 7 times would have accounted for a little over 13 GB of DRAM reads per step. I measured about 1.94 GB with the original code.

On both workloads the bytes read from DRAM were within 4% of the KV cache size, suggesting most of the repeated loads hit in cache. I didn't collect these counters for the 30 GB run.

Even if a load hits in L2, I still have to convert the row from f16 to f32 before using it. Going through the heads one at a time meant I was doing the same conversion 7 times.

## Fix B

With Fix A, a single thread already processes all 7 query heads for its range of tokens. I changed the loop order so I could convert 32 rows to f32, use them across all 7 heads and then move on to the next 32 rows. Each head still computes its own scores and maintains its own running softmax.

Here's the pseudocode for the keys of one KV head. I made the same change for the values.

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

To measure how much of the improvement came from processing 32 rows at a time, I also ran the new loop with one query head at a time. This kept the tiling in place while forcing each head to do its own conversion.

| 16 x 32K, f16 | Attention time |
|---|---:|
| Fix A | 499.60 ms |
| New loop, one head at a time | 473.64 ms |
| New loop, 7 heads together | 229.51 ms |

Tiling alone saved me 26 ms. Processing the 7 heads together saved another 244 ms, leaving a gap of about 53 ms with vLLM.

## Getting rid of the temporary buffers

For each tile I was writing 32 rows x 128 numbers x 4 bytes = 16 KiB of converted keys to a temporary buffer and another 16 KiB for the values. I then had to read them back to compute attention.

I changed the inner loop to load part of a key into a vector register, convert it to f32 and use it against all 7 queries while it was still in the register. I also added prefetching for the next tile. In the pseudocode below it takes several loads to go through a 128-number key.

```
for row in keys:
    dot = zeros(7)
    for offset in range(0, 128, 16):
        k = load_and_convert_16(row, offset)
        for head in query_heads:
            dot[head] += dot16(query[head][offset:offset+16], k)
```

I reran the version with temporary buffers alongside the register version, alternating which one ran first over five pairs. That's why the baseline below is 225.18 ms compared to 229.51 ms in the earlier run.

| Where I put the converted data | Attention time |
|---|---:|
| Temporary buffers | 225.18 ms |
| Registers | 183.05 ms |

I measured a reduction of 42.13 ms with a 95% confidence interval of ±0.87 ms. Since I changed the grouped computation and added prefetching at the same time, I can't attribute the entire 42 ms to removing the temporary buffers.

![Time for f16 attention across 28 layers falls from 1,492 to 500 to 230 to 183 ms. vLLM takes 177 ms.](/assets/img/kv-cache-wall/attention-time.svg)

## So did I catch up with vLLM?

At 16 x 32K the difference between the two f16 implementations was down to about 6 ms. It varied with the workload though. At 4 x 8K my implementation still took about 20% longer, and switching vLLM to bf16 with AMX brought its time at 16 x 32K down to about 131 ms.

## Effective KV bandwidth

To compare across cache sizes I divided the KV cache size by the time spent in attention. For the register version at 16 x 32K this gives me 30.06 GB / 0.183 seconds, or about 164 GB/s.

![Effective KV bandwidth at 16 x 32K goes from 20.2 to 164.2 GB/s. vLLM f16 gets 169.8 GB/s. A streaming read gets 241 GB/s.](/assets/img/kv-cache-wall/bandwidth.svg)

The dotted line is the 241 GB/s I measured reading memory on this machine. At that rate it would take about 125 ms to read the cache once. The effective bandwidth also accounts for the time spent converting rows, computing attention and waiting for other threads. Halving any workload's total attention time doubles its effective bandwidth even if the memory controller reads exactly the same number of bytes.

## How much faster is decode?

I then measured the complete decode step in llama.cpp with Qwen2.5-7B-Instruct, Q8_0 weights and an f16 cache with one stream per sequence. The timings below are in ms per step and go up to Fix B, which still uses the temporary buffers.

| Sequences x context | Original | Fix A | A+B |
|---|---:|---:|---:|
| 1 x 32K | 78.38 | 80.16 | 53.72 |
| 4 x 8K | 125.83 | 81.18 | 55.43 |
| 4 x 32K | 388.84 | 197.07 | 96.35 |
| 16 x 32K | 1,432.13 | 696.02 | 261.34 |

At 16 x 32K, decode time went from 1,432 ms to 261 ms, a **5.48x speedup**. The first two rows also give me a way to compare work assignment at a fixed cache size. Both have 32,768 cached tokens, or 1.88 GB. Splitting one sequence into four cost me an additional 47 ms per step with the original code. With both fixes the difference was less than 2 ms.

I still process every row, though splitting the work changes the order of floating-point additions and can change the last few bits. The original code and both fixes passed all 6,231 flash-attention reference cases in that build. When I deliberately broke the grouped code, 402 tests failed. The register version passed all 6,410 cases in its build.

One number I had to reconcile was the 1,492 ms I measured for attention alone. The entire decode step with the original code took only 1,432 ms. When I timed the attention calls during decoding, they took 1,381 ms. With Fix A the difference went the other way, from 500 ms in isolation to 649 ms inside the model. That changed my estimate of the speedup for attention from 2.99x to 2.13x.

## What about the 42 ms?

I repeated the comparison between the two versions of Fix B, this time measuring decode. The version with temporary buffers took 268.24 ms per step compared to 261.34 ms in the earlier run. The register version took 222.37 ms.

In this case the 42 ms I saved in the microbenchmark translated to a 46 ms saving per decode step. When I used the same benchmark to choose between f16 and q8_0 in [Part 3]({% post_url 2026-12-24-kv-cache-wall-cpu-part-3 %}), it picked the slower format in all 20 comparisons.

{% include kv-links.html %}
