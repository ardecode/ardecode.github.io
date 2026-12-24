---
layout: post
title: "The KV Cache Wall, Part 4: Which Sixteenth Do You Read?"
date: 2026-12-24 04:00:00 -0800
categories: [LLM, Inference, llama.cpp]
kv_part: 4
kv_label: "Which sixteenth do you read?"
excerpt: "I added 2.82 GB to the KV cache so I could read less of it. Decode went from 72 to 193 tokens/s."
search_title: "Sparse KV cache attention in llama.cpp on a 48-core Xeon"
description: "Picking 64 of 1,024 KV blocks took Qwen2.5-7B from 72 to 193 tokens/s across 16 sequences. I checked which answers changed on 3B and 7B."
image: "/assets/img/share/kv-cache-wall-cpu-part-4.png"
image_alt: "72 → 193 · Tokens/s across 16 sequences of 32K tokens"
read_next: ["life-of-a-token", "transformer-moe-exploration"]
last_modified_at: "2026-12-24T12:55:00-08:00"
---

{% include kv-series.html %}

I was getting 72 tokens/s in llama.cpp. At the full 241 GB/s I measured on this Xeon, my estimate was 93 tokens/s.

At 16 sequences of 32K tokens each, a decode step took 222.37 ms. I spent 174.86 ms in attention. That leaves 47.51 ms for everything else.

Reading the 30.06 GB of KV cache once at 241 GB/s takes 124.75 ms. Say I manage to do all the attention math in that time too.

That's 124.75 + 47.51 = 172.26 ms for 16 tokens. 16 / 0.17226 = 93 tokens/s.

That's a 1.29x speedup on paper. After [Part 3]({% post_url 2026-12-24-kv-cache-wall-cpu-part-3 %}) I wouldn't quote it as a benchmark result.

So I tried skipping 15 out of every 16 blocks.

## What if I pick the blocks at random?

At 32K tokens, with 32 tokens per block, I have 1,024 blocks per sequence for each KV head. Say I know exactly which 64 I need. They could be anywhere in memory. How much bandwidth do I lose jumping around like that?

So I picked 64 at random, put them in vLLM's block table and called its CPU attention kernel directly.

The 177 ms in Part 2 was for f16. In this earlier experiment I used bf16 with AMX. I also wanted each KV head to have its own list of blocks. So instead of giving vLLM 16 sequences with 4 KV heads each, I gave it 64 sequences with one KV head each.

I used that layout for both runs. I'll come back to what that cost me.

Across all 28 layers of Qwen2.5-7B on the same 48-core Xeon 8488C, attention went from 148 ms to 9.7 ms. I read a sixteenth of the data and got a 15.3x speedup.

I also tried picking individual tokens. For that I had to copy the selected tokens into a contiguous buffer first. In that comparison (a separate run), the copy alone took 10.2 ms. Attention on the selected blocks took 8.6 ms.

So I stuck with blocks.

## How do I pick the 64 blocks?

I tried two ways.

1. **Min/max keys.** For each block, keep the smallest and largest value in each dimension of the keys. Given a query, use those values to estimate how high a score any key in that block could get. I used a version of Quest that takes the largest of the 7 query heads' estimates for each block.
2. **2-bit keys.** Keep a 2-bit copy of the keys. Score the keys against the query and use those scores to pick the blocks.

Both have been tried before on GPUs. I wrote both selectors in C using AVX-512. Here's the first set of vLLM kernel runs again, this time including what it cost me to pick the blocks.

| How I picked the blocks | Selection + attention | Speedup |
|---|---:|---:|
| Full attention, all 1,024 blocks | 148 ms | 1x |
| Random, picked ahead of time | 9.7 ms | 15.3x |
| Min/max keys | 15.6 ms | 9.5x |
| 2-bit keys | 28.7 ms | 5.2x |

Going by this table, I'd pick min/max.

## Does the model still get the answer right?

On an easier multikey retrieval task, Qwen2.5-7B with min/max got 48 out of 50 right.

Then I filled the context with UUID key-value pairs, gave the model one of the keys and asked for its value.

It got **4 out of 50** right at 30K.

This is why I like this test. Every needle looks alike.

I ran both selectors in Transformers. I used the same 50 UUID questions for both models and kept a sixteenth of the blocks with each selector.

| Correct answers at 30K | 3B | 7B |
|---|---:|---:|
| Full attention | 28 | 44 |
| Min/max keys | 0 | 4 |
| 2-bit keys | 21 | 44 |

On 7B I could read the same number of blocks and get either 4 or 44 answers right depending on how I picked them.

So I put the 2-bit selector into llama.cpp. I'll come back to the 21.

## The 2-bit copy

For every 32 numbers along one dimension of the keys I also keep a minimum and a scale. Both f16. That's another 32 bits for 32 numbers.

So my 2-bit copy actually takes 3 bits per number. And I only make a copy of the keys. I still have the original 16-bit keys and 16-bit values.

That's 3/(16 + 16) = 9.375% extra. For my 30 GB of KV cache I need another 2.82 GB, before alignment and other bookkeeping.

I keep all 30 GB around. A block I don't need for this token might be the one I need for the next one.

At each layer, for each KV head, I use the 2-bit copy to estimate how much attention each of the 7 query heads would give each block. I add up the 7 scores for each block. I keep the first block, the two most recent complete blocks and any partial block at the end, and fill the remaining slots in order of score.

Then I run attention on those blocks with the original f16 keys and values. The 7 heads share the same list, so I can still use [Fix B from Part 2]({% post_url 2026-12-20-kv-cache-wall-cpu-part-2 %}).

![Each KV head uses the 2-bit index to pick 64 blocks. Attention reads their original f16 keys and values. All 1,024 blocks remain available for the next query.](/assets/img/kv-cache-wall/block-selection.svg)

## Where did the 15x go?

This is the part I got wrong.

I figured I knew how much the 2-bit selector would cost. I knew how many bytes it had to read and how much memory bandwidth I had. I added the time to read those bytes to my estimate for sparse attention and came up with about 7x.

I got 5.2x.

Reading the 2.82 GB at 241 GB/s would take 11.7 ms. When I timed the selector in the vLLM loop, it took 19.3 ms.

For comparison, vLLM took 9.7 ms to run attention on 64 random blocks.

**I spent twice as much time figuring out which blocks to read as I did running attention on them.**

I can't subtract 11.7 from 19.3 and call the remaining 7.6 ms compute time. The CPU can do both at once.

There's one problem with my 5.2x number. I made full attention use a separate block list per KV head. It doesn't need one.

I reran it with queries I captured from the model and synthetic KV pages. Same bf16, same AMX. Here's what I got with the index already built.

| vLLM, 16 x 32K | Time |
|---|---:|
| All blocks, separate list per KV head | 147.15 ms |
| All blocks, vLLM's usual layout | 130.99 ms |
| Pick the blocks and run attention | 28.07 ms |

That's where the 131 ms in Part 2 came from. I'd use 130.99 / 28.07 = **4.67x** if you're comparing against what vLLM already does. That's just the kernel replay. It leaves out building and updating the index.

## A complete decode step in llama.cpp

Back to llama.cpp and the f16 cache. I took the version that does the conversions in registers and ran it with and without selection.

![A 222.37 ms decode step falls to 82.78 ms. Picking blocks takes 17.48 ms and running attention on them takes 16.52 ms.](/assets/img/kv-cache-wall/decode-step.svg)

17.48 ms to figure out which blocks to read. 16.52 ms to run attention on them. Another 0.43 ms to keep the index up to date.

That's 34.43 ms against 174.86 ms for full attention. 5.08x faster.

The whole step went from 222.37 ms to 82.78 ms. I process 16 tokens in a step, one per sequence. So I went from 16/0.22237 to 16/0.08278, or **72 to 193 tokens/s**.

Divide by 16 and that's 4.5 to 12.1 tokens/s per sequence.

I used Q8_0 weights and separate cache streams in llama.cpp. Four different synthetic prompts repeated across 16 streams. I fed both runs the same continuation tokens and computed the logits. The timings leave out prefill, sampling and client I/O. I haven't measured selection in the default unified-cache server.

## The first decode step

I built the index on the first decode step. That took 173 ms. So the first step with selection took 258 ms. The first step with full attention took 222 ms.

I added up the times after each step, including the 173 ms.

![Including index construction, selective decode is behind after one step, ahead by the second and 2.52x faster over 33 steps.](/assets/img/kv-cache-wall/break-even.svg)

By the end of the second step I was ahead in all five paired runs.

Over 33 steps, 7.34 seconds came down to 2.91 seconds including the index build. That's 2.52x. Once the index is built I get 2.69x.

Now if you just gave me a fresh 32K prompt, I spent about 225 seconds prefilling it. Saving 4.43 seconds after that isn't going to make the whole request 2.52x faster.

## Did llama.cpp get the answers right?

For the timings I fed both runs the same tokens. I could have got every answer wrong and still got 193 tokens/s.

So I let llama.cpp generate the answers. I used the version with the temporary buffers for this test. Same 50 UUID questions I used in Transformers, same 7B model.

Full attention got 44 right. With selection I got 45. All 44 I got right earlier, plus one more.

I also tried 150 different questions on a GPU using Transformers. Full attention got 138 right. With selection I got 135. I lost 3 and didn't pick up any.

I wouldn't read too much into the extra answer on the Xeon. I was more interested in the 7 I lost on 3B.

## What happened on 3B?

Back to Transformers for both models. One difference worth mentioning here. My Python code scores the 2-bit keys with floating-point queries. The C code quantizes the queries to 8 bits. I checked the two on 20 prompts. They picked about 95% of the same blocks and generated the same text on all 20.

For each token on the original 50 UUID questions I looked at the scores with full attention. How much of the attention probability went to the tokens I kept? I averaged that over decode.

| Model | Attention mass kept | All blocks | One sixteenth |
|---|---:|---:|---:|
| Qwen2.5-7B | 86.7% | 44/50 | 44/50 |
| Qwen2.5-3B | 87.0% | 28/50 | 21/50 |

So 3B kept slightly more.

I thought I'd have 7 answers that went from right to wrong. I had 8. One question it got wrong with full attention it now got right.

Five of the 8 looked like it picked up the wrong entry. The other 3 were more interesting. It got at least the first 8 characters of the UUID right and then went off.

What if I let it use the actual attention scores to pick the blocks? I have to run full attention to get those scores, so it's a pretty expensive way to save time. But it lets me take the 2-bit estimate out of the picture.

All 3 partial copies came back correct.

The other 5 were still wrong. And I lost 2 that the 2-bit selector got right.

I went from 21 to 22.

## Which 44?

I compared the two sets of 44 answers on 7B in Transformers. I lost one and picked up another. If I'd just compared the two totals I'd have missed both.

There were 24 questions both models got right with full attention. Of those 24, 3B lost 6 and 7B lost one.

These are 50 synthetic prompts. I ran 3B on a Xeon and 7B on a GPU, both in Transformers. I can't tell from this how much of the difference is model size. And I wouldn't use 87% as a cutoff for deciding how much of the cache I can skip.

I started out trying to make decode faster by cutting the size of the KV cache roughly in half.

I ended up adding 2.82 GB to it so I could read less of it.

{% include kv-links.html %}
