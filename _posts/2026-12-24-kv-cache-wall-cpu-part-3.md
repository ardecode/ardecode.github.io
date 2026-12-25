---
layout: post
title: "The KV Cache Wall, Part 3: The Benchmark That Was Wrong 20 Times in a Row"
date: 2026-12-24 03:00:00 -0800
categories: [LLM, Inference, llama.cpp]
kv_part: 3
kv_label: "When the benchmark gets it wrong"
search_title: "Why llama.cpp benchmarks picked the slower KV cache format"
description: "I timed f16 and q8_0 on two Xeons at 8K and 16K. In all 20 pairs the faster kernel in isolation gave me slower decode in llama.cpp."
image: "/assets/img/share/kv-cache-wall-cpu-part-3.png"
image_alt: "20 out of 20 · How often the benchmark picked the slower format"
read_next: ["aiperf-cpu-governor-ttft", "long-prompts-break-ttft-slo"]
last_modified_at: "2026-12-24T12:55:00-08:00"
excerpt: "I compared f16 and 8-bit KV caches in llama.cpp. In all 20 paired runs, the faster format in my attention microbenchmark gave me slower decode."
---

{% include kv-series.html %}

I wrote a microbenchmark to compare f16 and 8-bit KV cache performance in llama.cpp. Across 20 paired runs, the microbenchmark picked the 8-bit cache every time. When I ran the model, I got faster decode with f16 in all 20.

## Why was I benchmarking attention on its own?

Every time I change a loop in the attention kernel I want to try it at 8K, 16K and 32K context, varying the number of sequences and threads. On my Xeon, prefilling a fresh 32K prompt alone takes about 225 seconds. I can run quite a few of these comparisons in that time if I allocate the keys and values myself and call the kernel directly.

That's how I tested the changes in [Part 2]({% post_url 2026-12-20-kv-cache-wall-cpu-part-2 %}). For the last change, where I removed the temporary buffers, I also measured the improvement in decode time. I ran Qwen2.5-7B with 16 sequences of 32K tokens each and an f16 KV cache on 48 cores of a Xeon 8488C.

| What I timed | Time saved per step |
|---|---:|
| Attention by itself | 42.13 ms |
| Attention inside llama.cpp | 44.57 ms |
| The whole decode step | 45.87 ms |

The microbenchmark predicted I'd save 42.13 ms per step and I saved 45.87 ms during decode. Being off by less than 4 ms seemed reasonable to me, so I used the same benchmark to compare KV cache formats.

## f16 or 8-bit?

In [Part 1]({% post_url 2026-12-18-kv-cache-wall-cpu %}) I was getting 8.4 tokens/s with an 8-bit KV cache and 18.4 tokens/s with f16. Changing how llama.cpp distributed the work across threads brought 8-bit up to 17.3 tokens/s. I wanted to compare the formats again now that I could use the same work assignment for both.

I used the same work assignment (Fix A) for both formats and disabled the shared conversion across query heads (Fix B) since it only supports f16. I kept the 8-bit weights and 48 threads the same and timed attention across all 28 layers for one sequence at 16K context.

| KV cache | Attention |
|---|---:|
| f16 | 26.65 ms |
| q8_0 | 18.68 ms |

Going by the 26.65 ms I measured with f16 and 18.68 ms with an 8-bit KV cache, I'd expect switching to 8-bit to save about 8 ms per decode step. Instead, when I ran 64 decode steps in llama.cpp, the average step time increased from 55.54 ms to 59.69 ms.

| KV cache | Time per step |
|---|---:|
| f16 | 55.54 ms |
| q8_0 | 59.69 ms |

Between the 8 ms I expected to save and the 4 ms I lost, I had about 12 ms to account for.

## Attention inside llama.cpp

To understand where the difference came from, I measured the time spent in attention during model decoding. I summed the timings across all 28 layers and used a separate run with the timers disabled to measure the complete step.

![On the first Xeon at 16K, f16 attention falls from 26.65 to 16.02 ms inside the model. The 8-bit time barely changes.](/assets/img/kv-cache-wall/precision.svg)

With the 8-bit cache, attention took 19.05 ms during decode, within 0.4 ms of the 18.68 ms I measured in isolation. With f16 it took 16.02 ms, over 10 ms less than in the microbenchmark. The change in attention timings alone accounted for about 11 of the 12 ms.

## Two machines, two context lengths

I repeated the comparison at 8K and 16K on two AWS m7i.metal-24xl instances with five paired runs per configuration. The table shows the average time for a complete decode step.

| Xeon | Context | f16 | q8_0 | Extra time with q8_0 |
|---|---:|---:|---:|---:|
| First | 8K | 47.54 ms | 50.08 ms | 5.3% |
| First | 16K | 55.54 ms | 59.69 ms | 7.5% |
| Second | 8K | 48.16 ms | 49.56 ms | 2.9% |
| Second | 16K | 55.68 ms | 58.97 ms | 5.9% |

In all 20 pairs the 8-bit cache was faster in isolation. During decoding, f16 was faster in all 20 whether I measured just the attention calls or the entire step.

## Replaying the same step

I had matched llama.cpp's padded cache dimensions and masked the unused positions, but I was still generating my own queries, keys and values. To check whether the inputs explained the difference, I captured the queries, keys, values and attention masks midway through decoding on the second machine.

I replayed that step outside llama.cpp, keeping even the offsets within the memory pages the same. These timings are for attention alone at 16K.

| | f16 | q8_0 |
|---|---:|---:|
| Inside llama.cpp | 14.61 ms | 19.02 ms |
| Replay the same data | 22.19 ms | 17.96 ms |

With the same inputs, **f16 was faster by 4.41 ms during decode and 8-bit was faster by 4.23 ms on replay**. I also tested two other differences between the replay and the model.

| Replay at 16K | f16 | q8_0 |
|---|---:|---:|
| Read another 128 MiB between layers | 20.90 ms | 17.92 ms |
| Keep each KV head contiguous | 19.24 ms | 16.07 ms |

In the microbenchmark I go directly from one layer's attention call to the next. During decode the CPU reads weights and does other work between those calls. Adding reads between layers didn't reproduce the ranking I saw in the model, and neither did changing the layout. I got the same result at 8K. I still haven't isolated what makes f16 faster during decode.

## What I do now

I still use the microbenchmark when I'm working on the kernel since I can try several loop changes in the time it takes to prefill one 32K prompt. To choose a KV cache format, I run 64 decode steps with each format and compare the complete step times with attention timers disabled.

On these two machines, choosing the format based on the microbenchmark would have cost me 2.9 to 7.5% per step. That's with Fix A enabled and Fix B disabled. I'd repeat the comparison if I changed the implementation.

For the next experiment I went back to the f16 implementation from Part 2. This time I wanted to see how much of the KV cache I could skip reading and still get the same answers.

{% include kv-links.html %}
