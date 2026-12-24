---
layout: post
title: "The KV Cache Wall, Part 3: The Benchmark That Was Wrong 20 Times in a Row"
date: 2026-12-24 03:00:00 -0800
categories: [LLM, Inference, llama.cpp]
kv_part: 3
kv_label: "When the benchmark gets it wrong"
excerpt: "I ran 20 pairs of tests, f16 against an 8-bit KV cache. Time attention on its own and 8-bit wins all 20. Run the model and f16 wins all 20."
search_title: "Why llama.cpp benchmarks picked the slower KV cache format"
description: "I timed f16 and q8_0 on two Xeons at 8K and 16K. In all 20 pairs the faster kernel in isolation gave me slower decode in llama.cpp."
image: "/assets/img/share/kv-cache-wall-cpu-part-3.png"
image_alt: "20 out of 20 · How often the benchmark picked the slower format"
read_next: ["aiperf-cpu-governor-ttft", "long-prompts-break-ttft-slo"]
last_modified_at: "2026-12-24T12:55:00-08:00"
---

{% include kv-series.html %}

I ran 20 pairs of tests, f16 against an 8-bit KV cache. Time attention on its own and 8-bit wins all 20. Run the model and f16 wins all 20.

## Why was I benchmarking attention on its own?

Say I change a loop in llama.cpp's attention kernel. I want to know if it helped at 8K, 16K and 32K, with one sequence and with several sequences, at different thread counts.

I can load the model, fill up the KV cache and start decoding. Just prefilling a fresh 32K prompt on my Xeon takes about 225 seconds.

Or I can allocate the keys and values, give the kernel a query and call it directly.

That's how I timed the changes in [Part 2]({% post_url 2026-12-20-kv-cache-wall-cpu-part-2 %}).

I took the last change from Part 2, where I got rid of the temporary buffers. Same Qwen2.5-7B, 16 sequences of 32K tokens each, f16 KV cache, 48 cores on a Xeon 8488C.

| What I timed | Time saved per step |
|---|---:|
| Attention by itself | 42.13 ms |
| Attention inside llama.cpp | 44.57 ms |
| The whole decode step | 45.87 ms |

I was off by less than 4 ms. I figured I could use the same benchmark to pick a KV cache format.

## f16 or 8-bit?

In [Part 1]({% post_url 2026-12-18-kv-cache-wall-cpu %}) I got 8.4 tokens/s with an 8-bit cache and 18.4 with f16. But the two were dividing the work across threads differently. Once I fixed that, 8-bit went up to 17.3.

So I wanted to do this comparison again.

I turned on Fix A for both. I turned off Fix B since it only works with f16. Same 8-bit weights, same 48 threads. One sequence, 16K context.

I timed attention across all 28 layers.

| KV cache | Attention |
|---|---:|
| f16 | 26.65 ms |
| q8_0 | 18.68 ms |

Almost 8 ms saved per step. I'd have expected 8-bit to win quite comfortably.

Then I ran 64 decode steps in llama.cpp.

| KV cache | Time per step |
|---|---:|
| f16 | 55.54 ms |
| q8_0 | 59.69 ms |

I went from saving 8 ms to losing 4 ms.

Where did the 12 ms go?

## Attention inside llama.cpp

I added timers around attention in llama.cpp and summed up the time across all 28 layers. I used a separate run with the timers turned off for the whole step.

![On the first Xeon at 16K, f16 attention falls from 26.65 to 16.02 ms inside the model. The 8-bit time barely changes.](/assets/img/kv-cache-wall/precision.svg)

Look at the orange line. 18.68 ms to 19.05 ms. I was off by less than half a millisecond for the 8-bit cache.

For f16 I was off by more than 10 ms.

That's 11 of the 12 ms accounted for just by timing attention inside the model.

## Two machines, two context lengths

I tried two AWS m7i.metal-24xl instances, at 8K and 16K. Five paired runs each. Here are the averages for a complete decode step.

| Xeon | Context | f16 | q8_0 | Extra time with q8_0 |
|---|---:|---:|---:|---:|
| First | 8K | 47.54 ms | 50.08 ms | 5.3% |
| First | 16K | 55.54 ms | 59.69 ms | 7.5% |
| Second | 8K | 48.16 ms | 49.56 ms | 2.9% |
| Second | 16K | 55.68 ms | 58.97 ms | 5.9% |

In each of the 20 pairs, 8-bit won in isolation. In each of the same 20 pairs, f16 won both inside the model's attention calls and over the whole step.

## Replaying the same step

One difference was obvious. I was making up the queries, keys and values.

I'd already matched the padded cache dimensions in llama.cpp and masked out the unused positions. On the second machine I captured the queries, keys, values and masks midway through decode. I even kept the same offsets within the memory pages when I replayed them.

Here's 16K again. Just attention for that one step.

| | f16 | q8_0 |
|---|---:|---:|
| Inside llama.cpp | 14.61 ms | 19.02 ms |
| Replay the same data | 22.19 ms | 17.96 ms |

**Inside llama.cpp, f16 won by 4.41 ms. Replay the same data and 8-bit won by 4.23 ms.**

I tried two more things.

| Replay at 16K | f16 | q8_0 |
|---|---:|---:|
| Read another 128 MiB between layers | 20.90 ms | 17.92 ms |
| Keep each KV head contiguous | 19.24 ms | 16.07 ms |

In the model, between two attention calls, the CPU goes off and reads weights and does quite a bit of other work. In my benchmark it goes straight to the next layer's attention.

I thought the extra reads in between might be enough to change the result. They weren't. Neither was changing the layout. Same story at 8K.

So why is f16 faster inside the model?

I don't know.

## What I do now

If I'm changing a loop in the attention kernel, I'll still time it on its own. I can try a lot of things in the time it takes me to prefill one 32K prompt.

If I'm picking a KV cache format for this setup, I'll load the model and run 64 decode steps with each. And I'll leave the timers around attention turned off.

This was with Fix A on and Fix B off. Change the implementation and I'd run the comparison again.

On these two boxes, going by the kernel benchmark would have cost me 2.9 to 7.5% per step.

{% include kv-links.html %}
