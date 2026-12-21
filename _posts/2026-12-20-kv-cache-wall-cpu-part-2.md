---
layout: post
title: "The KV Cache Wall, Part 2: Which Sixteenth Do You Read?"
date: 2026-12-20
categories: [LLM, Inference, llama.cpp]
description: "Reading a sixteenth of the KV cache makes CPU attention 15x faster. But the cheap way to pick that sixteenth gets 4 of 50 answers right, and the accurate way spends twice as long choosing as attention spends reading. Bare-metal Xeon numbers, and a correction to Part 1."
---

Read a sixteenth of the KV cache and attention gets 15x faster. Pick the wrong sixteenth and the model gets 4 out of 50 questions right.

In [Part 1]({% post_url 2026-12-18-kv-cache-wall-cpu %}) I made llama.cpp read the KV cache faster. But say I get it to use all the memory bandwidth the CPU has. At 16 sequences of 32K tokens each, I still have to read about 30 GB of KV cache to generate one more token per sequence.

Do I have to read all 30 GB?

Several GPU papers do roughly the same thing. For every query, figure out which blocks of the KV cache matter and run attention on just those blocks.

I wanted to see how well this works on a CPU. So I started by skipping the part where I figure out which blocks matter.

## What if I pick them at random?

At 32K tokens, with 32 tokens per block, I have 1,024 blocks per sequence. I picked 64 at random, put them in vLLM's block table and called its CPU attention kernel directly.

My first question was whether I'd lose bandwidth. I'm reading a sixteenth of the data, but the 64 blocks I picked could be anywhere in memory.

Turns out the CPU does just fine.

Across all 28 layers of Qwen2.5-7B, with 16 sequences of 32K tokens each, attention went from 148 ms to 9.7 ms. I read 16x less data and got a 15.3x speedup.

I also tried picking individual tokens. For that I had to copy the selected tokens into a contiguous buffer first. In that comparison (a separate run), the copy alone took 10.2 ms. Attention on the selected blocks took 8.6 ms.

So I stuck with blocks.

## How do I pick the 64 blocks?

I tried two ways.

- **Min/max keys.** For each block, keep the smallest and largest value in each dimension of the keys. Given a query, use those values to estimate how high a score any key in that block could get. This is what Quest does.
- **2-bit keys.** Keep a 2-bit copy of the keys. Score the keys against the query and use those scores to pick the blocks.

Both have been tried before on GPUs. What I wanted to measure was how much time I'd spend doing this on a CPU, every layer, every decode step.

I wrote both selectors in C using AVX-512 and ran them inside the decode loop on all 48 cores of a bare-metal Xeon 8488C.

Same 16 sequences, same 32K context, same 64 blocks per sequence.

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

I simulated both selectors in Qwen2.5-3B and 7B. For each model and context length, I used the same 50 samples for all three runs.

| Correct answers out of 50 | 3B, 16K | 3B, 30K | 7B, 16K | 7B, 30K |
|---|---:|---:|---:|---:|
| Full attention | 35 | 28 | 49 | 44 |
| Min/max keys | 1 | 0 | 8 | 4 |
| 2-bit keys | 32 | 21 | 48 | 44 |

On 7B at 30K, I could read the same number of blocks and get either 4 or 44 answers right depending on how I picked them.

What about 3B? At 30K, even with 2-bit keys, I went from 28 to 21. Am I picking the wrong blocks or do I need to read more than 64 out of every 1,024?

I ran full attention and used the actual attention scores to pick the best sixteenth of the blocks. This is my oracle. It's expensive, but it gives me something to compare against.

On 3B, on the UUID task, min/max picked up 44% of the blocks the oracle picked. With 2-bit keys that went up to 84%.

And how many answers did the oracle get right at 30K? 22.

So even with the actual attention scores, I was still 6 answers short of full attention. With 2-bit keys I was 7 short. I'd try increasing the budget on 3B before spending more time improving the selector.

These are synthetic tasks, 50 samples each, on one model family. I wouldn't read much into the difference between 48 and 49. Going from 49 to 8 is hard to miss.

## Where did the 15x go?

This is the part I got wrong.

I figured I knew how much the 2-bit selector would cost. I knew how many bytes it had to read and how much memory bandwidth I had. I added the time to read those bytes to my estimate for sparse attention and came up with about 7x.

I got 5.2x.

Reading the 2-bit keys at full memory bandwidth would take 11.7 ms. When I timed the selector in the loop, it took 19.3 ms.

For comparison, vLLM took 9.7 ms to run attention on 64 random blocks.

**I spent twice as much time figuring out which blocks to read as I did running attention on them.**

The 11.7 ms is a bandwidth estimate. I can't subtract it from 19.3 ms and call the difference compute time. The CPU can do both at once. What I can say is that counting bytes gave me a pretty bad estimate of how fast the selector would run.

## One correction to Part 1

Part 1 was on a 32-core cloud VM shared with other tenants. I reran the llama.cpp experiments on the same 48-core Xeon I used here, with the box to myself. Five runs per number. This time I also had memory-controller counters.

I wanted to check something. With grouped-query attention, 7 query heads use the same KV head. Was the original code reading the same row from DRAM 7 times?

No. Even the original code read each KV byte from DRAM about once, within 4%. The other 6 reads hit in cache.

So what changed when I applied both fixes? At 4 x 8K, the original code retired 0.47 instructions per cycle. With both fixes it retired 1.1. About the same amount of data came off DRAM and throughput more than doubled.

Here's how the numbers compare. All throughput numbers are in tokens/s, before and after the fixes.

| Sequences x context | KV cache | Part 1, VM | Bare metal |
|---|---|---:|---:|
| 4 x 8K | f16 | 26.2 → 62.0 (2.37x) | 31.7 → 73.0 (2.30x) |
| 1 x 16K | q8_0 | 8.1 → 14.5 (1.78x) | 8.4 → 17.3 (2.05x) |
| 16 x 2K | f16 | 122.8 → 211.3 (1.72x) | 159.6 → 253.0 (1.59x) |
| 1 x 16K | f16 | 17.6 → 19.6 (1.11x) | 18.4 → 21.5 (1.17x) |

I'd go with up to 2.3x. For most rows the 95% confidence intervals were within 1.5% of the mean.

Two other things I wanted to check from Part 1.

**How much of vLLM's lead is AMX?** At 4 x 8K, turning AMX off made vLLM's attention kernel about 1.2x slower. That still leaves a gap. My next suspect is the work llama.cpp does to convert each row before the math. Even when I made the data fit in L2 and L3, the fixed code was only 1.2 to 1.4x faster than when it had to go to DRAM.

**What about a bf16 KV cache?** At 1 x 16K, bf16 did 8.2 tokens/s. That's about where q8_0 was. f16 did 18.4. Only f16 and f32 got the fast split path. With Fix A, bf16 went up to 17.5 tokens/s.

## So how much faster is decode?

I haven't measured a full decode step yet.

Adding the weights back in, my estimate for 16 sequences of 32K tokens each is about 201 ms per step with dense attention and 99 ms with 2-bit selection. Roughly 2x. That's the number I want to verify next.

The number I keep coming back to is 19.3 ms. Say I make vLLM's attention kernel twice as fast tomorrow. On those 64 blocks I'd save about 5 ms. I'd still spend 19 ms picking them.

That's where I'd look next.

Reading a sixteenth of the cache is easy. Choosing the right sixteenth is the hard part.
