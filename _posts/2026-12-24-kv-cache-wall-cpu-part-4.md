---
layout: post
title: "The KV Cache Wall, Part 4: Which Sixteenth Do You Read?"
date: 2026-12-24 04:00:00 -0800
categories: [LLM, Inference, llama.cpp]
kv_part: 4
kv_label: "Which sixteenth do you read?"
search_title: "Sparse KV cache attention in llama.cpp on a 48-core Xeon"
description: "Picking 64 of 1,024 KV blocks took Qwen2.5-7B from 72 to 193 tokens/s across 16 sequences. I checked which answers changed on 3B and 7B."
image: "/assets/img/share/kv-cache-wall-cpu-part-4.png"
image_alt: "72 → 193 · Tokens/s across 16 sequences of 32K tokens"
read_next: ["life-of-a-token", "transformer-moe-exploration"]
last_modified_at: "2026-12-24T12:55:00-08:00"
excerpt: "I went from 72 to 193 tokens/s in llama.cpp by adding a 2.82 GB index to the KV cache so I could read less of it per step."
---

{% include kv-series.html %}

With the f16 changes from Part 2, I was getting 72 tokens/s in llama.cpp across 16 sequences at 32K context each. That's one token per sequence every 222.37 ms. Before making any more changes to the attention kernel, I wanted to estimate how much faster I could decode if I could process the KV cache at the full 241 GB/s I measured on this Xeon.

I measured 174.86 ms in attention during decode, leaving 47.51 ms for the rest of the step. Reading the 30.06 GB cache once at 241 GB/s would take 124.75 ms. Assuming I could do all the attention computation in that time, each step would take 124.75 + 47.51 = 172.26 ms for 16 tokens.

That works out to 16 / 0.17226 = 93 tokens/s, a 1.29x speedup. After what I measured in [Part 3]({% post_url 2026-12-24-kv-cache-wall-cpu-part-3 %}), I'd treat that as an estimate. Even at that bandwidth I'd only gain about 21 tokens/s if I continued reading every row. I decided to try reading one out of every 16 blocks.

## What if I pick the blocks at random?

At 32K context and 32 tokens per block, each KV head has 1,024 blocks per sequence. Before spending time on how to select 64 of them, I wanted to measure the cost of accessing 64 blocks scattered across memory. I picked them at random, populated vLLM's block table and called its CPU attention kernel directly.

I ran this experiment earlier with bf16 and AMX, which is why the baseline differs from the 177 ms for f16 in Part 2. To give each KV head its own block list, I represented 16 sequences with 4 KV heads each as 64 sequences with one KV head each. I used this layout for both full and sparse attention.

Across all 28 layers of Qwen2.5-7B on the same 48-core Xeon 8488C, attention time dropped from 148 ms to 9.7 ms. Reading a sixteenth of the data gave me a 15.3x speedup even with randomly selected blocks.

I also tried selecting individual tokens, which required copying them into a contiguous buffer. In a separate comparison the copy alone took 10.2 ms, more than the 8.6 ms I spent running attention on selected blocks. I used blocks for the remaining experiments.

## How do I pick the 64 blocks?

I implemented two selectors in C using AVX-512, both based on approaches previously tried on GPUs.

1. **Min/max keys.** For each block, keep the smallest and largest value in each dimension of the keys. Given a query, use those values to estimate how high a score any key in that block could get. I used a version of Quest that takes the largest of the 7 query heads' estimates for each block.
2. **2-bit keys.** Keep a 2-bit copy of the keys. Score the keys against the query and use those scores to pick the blocks.

I repeated the vLLM kernel comparison including the time spent selecting blocks.

| How I picked the blocks | Selection + attention | Speedup |
|---|---:|---:|
| Full attention, all 1,024 blocks | 148 ms | 1x |
| Random, picked ahead of time | 9.7 ms | 15.3x |
| Min/max keys | 15.6 ms | 9.5x |
| 2-bit keys | 28.7 ms | 5.2x |

Min/max gave me the lowest combined time, so I started there when I checked retrieval accuracy.

## Does the model still get the answer right?

With min/max, Qwen2.5-7B answered 48 out of 50 questions correctly on an easier multikey retrieval task. When I filled the context with UUID key-value pairs and asked for the value corresponding to a given key, it got **4 out of 50** right at 30K. I used UUIDs because every entry looks similar.

I compared both selectors in Transformers using the same 50 UUID questions for each model and keeping a sixteenth of the blocks in each case.

| Correct answers at 30K | 3B | 7B |
|---|---:|---:|
| Full attention | 28 | 44 |
| Min/max keys | 0 | 4 |
| 2-bit keys | 21 | 44 |

On 7B, changing how I picked the blocks took me from 4 to 44 correct answers for the same number of blocks read. I chose the 2-bit selector for llama.cpp and looked into the 21 correct answers on 3B separately.

## The 2-bit copy

For every 32 numbers along one dimension of the keys, I store an f16 minimum and an f16 scale. Those additional 32 bits per group of 32 bring the storage cost of the 2-bit copy to 3 bits per number.

I only index the keys and keep the original 16-bit keys and 16-bit values since a block I skip for one token may be needed for the next. This adds 3/(16 + 16) = 9.375% to the 30 GB KV cache, or another 2.82 GB before alignment and bookkeeping.

At each layer, for each KV head, I use the 2-bit copy to estimate how much attention each of the 7 query heads would give each block. I add up the 7 scores for each block. I keep the first block, the two most recent complete blocks and any partial block at the end, and fill the remaining slots in order of score.

Then I run attention on those blocks with the original f16 keys and values. The 7 heads share the same list, so I can still use [Fix B from Part 2]({% post_url 2026-12-20-kv-cache-wall-cpu-part-2 %}).

![Each KV head uses the 2-bit index to pick 64 blocks. Attention reads their original f16 keys and values. All 1,024 blocks remain available for the next query.](/assets/img/kv-cache-wall/block-selection.svg)

## Where did the 15x go?

I estimated the cost of the 2-bit selector by dividing the number of bytes it had to read by the memory bandwidth I measured. Adding that to the time for sparse attention gave me an estimated speedup of about 7x. I measured 5.2x.

Reading 2.82 GB at 241 GB/s would take 11.7 ms. The selector took 19.3 ms in the vLLM loop, roughly twice the 9.7 ms it took to run attention on 64 random blocks. Since the CPU can overlap computation and memory accesses, the 7.6 ms difference between 19.3 and 11.7 ms doesn't tell me how much time I spent on computation alone.

I also had to revisit the baseline for the 5.2x speedup. Full attention doesn't need a separate block list per KV head, so I repeated the comparison including vLLM's usual layout. I replayed queries captured from the model against synthetic KV pages, using bf16 with AMX and an already built index.

| vLLM, 16 x 32K | Time |
|---|---:|
| All blocks, separate list per KV head | 147.15 ms |
| All blocks, vLLM's usual layout | 130.99 ms |
| Pick the blocks and run attention | 28.07 ms |

The 131 ms I quoted in Part 2 comes from this run. Relative to vLLM's usual layout, the speedup was 130.99 / 28.07 = **4.67x** for the kernel replay, excluding index construction and updates.

## A complete decode step in llama.cpp

In llama.cpp I used the f16 implementation from Part 2 that converts rows in registers and measured complete decode steps with and without block selection.

![A 222.37 ms decode step falls to 82.78 ms. Picking blocks takes 17.48 ms and running attention on them takes 16.52 ms.](/assets/img/kv-cache-wall/decode-step.svg)

I spent 17.48 ms selecting blocks, 16.52 ms computing attention on them and 0.43 ms updating the index. Together these took 34.43 ms compared to 174.86 ms for full attention, a 5.08x speedup.

The complete step went from 222.37 ms to 82.78 ms. Since I generate 16 tokens per step, one per sequence, throughput went from 16/0.22237 to 16/0.08278, or **72 to 193 tokens/s**. Per sequence I was getting 4.5 and 12.1 tokens/s respectively.

I used Q8_0 weights and separate cache streams in llama.cpp. I repeated four different synthetic prompts across 16 streams. I fed both runs the same continuation tokens and computed the logits. The timings leave out prefill, sampling and client I/O. I haven't measured selection in the default unified-cache server.

## The first decode step

Building the index took 173 ms on the first decode step, bringing that step to 258 ms compared to 222 ms with full attention. To see how many steps it took to recover that cost, I plotted cumulative decode time including the 173 ms.

![Including index construction, selective decode is behind after one step, ahead by the second and 2.52x faster over 33 steps.](/assets/img/kv-cache-wall/break-even.svg)

By the end of the second step selection was faster in all five paired runs. Over 33 steps, decode time dropped from 7.34 seconds to 2.91 seconds including the index build, a 2.52x speedup compared to 2.69x with the index already built.

For a fresh 32K prompt I also spend about 225 seconds on prefill. Saving 4.43 seconds during decode has a much smaller effect on the total request time in that case.

## Did llama.cpp get the answers right?

For the throughput measurements I supplied the continuation tokens, so the 193 tokens/s tells me nothing about whether the model retrieved the right UUID. I ran the same 50 questions from Transformers on 7B again, this time letting llama.cpp generate the answers using the implementation with temporary buffers.

With full attention I got 44 right. With selection I got the same 44 plus one more, bringing the total to 45. On a separate set of 150 questions in Transformers on a GPU, I went from 138 correct answers to 135, losing 3 and gaining none.

I wouldn't draw a conclusion from the one additional correct answer on the Xeon. I was more interested in understanding why the score on 3B dropped by 7.

## What happened on 3B?

I used Transformers for both models to investigate the drop from 28 to 21 on 3B. My Python code scores the 2-bit keys with floating-point queries. The C code quantizes the queries to 8 bits. I checked the two on 20 prompts. They picked about 95% of the same blocks and generated the same text on all 20.

For each token generated on the original 50 UUID questions, I summed the attention probabilities that full attention assigned to the positions my selector kept. I averaged that sum over decode to get the attention mass retained by each model.

| Model | Attention mass kept | All blocks | One sixteenth |
|---|---:|---:|---:|
| Qwen2.5-7B | 86.7% | 44/50 | 44/50 |
| Qwen2.5-3B | 87.0% | 28/50 | 21/50 |

3B actually retained slightly more attention probability. When I compared individual answers, the drop of 7 came from 8 correct answers becoming incorrect and one incorrect answer becoming correct.

In five of the 8 cases the model appeared to retrieve a different entry. In the other 3 it copied at least the first 8 characters of the correct UUID before diverging. To isolate the effect of estimating scores with 2-bit keys, I ran full attention and used the actual attention scores to select the blocks. This requires doing the work I'm trying to avoid, but it lets me test the selection rule independently of the estimate.

All 3 partial copies came back correct. The other 5 were still wrong and I lost 2 answers the 2-bit selector had got right, taking the total from 21 to 22.

## Which 44?

On 7B in Transformers, full attention and selection each got 44 answers right. Comparing them question by question showed that I lost one and gained another. Of the 24 questions both models answered correctly with full attention, 3B lost 6 with selection and 7B lost one.

I ran these 50 synthetic prompts in Transformers with 3B on a Xeon and 7B on a GPU, so I can't isolate the effect of model size. Given how differently the two models behaved at similar retained attention probabilities, I wouldn't use 87% as a cutoff for deciding how much of the cache to skip.

I started out trying to speed up decode by cutting the size of the KV cache roughly in half. The change that got me from 72 to 193 tokens/s on this workload added 2.82 GB to the cache so I could read less of it per step.

{% include kv-links.html %}
