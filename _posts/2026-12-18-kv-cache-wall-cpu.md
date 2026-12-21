---
layout: post
title: "The KV Cache Wall, Part 1: Making llama.cpp CPU Decode Up to 2.4x Faster"
date: 2026-12-18
categories: [LLM, Inference, llama.cpp]
description: "Quantizing llama.cpp's KV cache to 8 bits halved decode speed on a Sapphire Rapids Xeon. Three sources of inefficiency in its CPU attention, and two fixes that make decode up to 2.4x faster with no added approximation. Part 1 of a series."
---

**I made the KV cache half the size. Decode got twice as slow.**

> **Update, 20 December 2026:** I reran everything on a bare-metal 48-core Xeon 8488C, with five runs per number and hardware counters. The fixes hold up: decode is up to 2.3x faster there (2.4x on the VM below). [Part 2]({% post_url 2026-12-20-kv-cache-wall-cpu-part-2 %}) has the new numbers, answers the open questions at the end of this post, and asks what happens when you read less of the cache. The numbers below are the original pilot runs.

On a 32-core Xeon, Qwen2.5-7B in llama.cpp decodes one sequence at 16K context at 16.4 tokens/s with an f16 KV cache. Quantize that cache to 8 bits and it drops to 8.2 tokens/s.

That surprised me. CPU decoding is bound by memory bandwidth. Reading fewer bytes should help.

So I looked at how llama.cpp reads the KV cache. What I found led to two changes that make end-to-end decode up to 2.4x faster, with the same model, the same cache precision and no added approximation.

## The KV cache wall

When you decode one token, the CPU reads every weight and every token you've stored for every sequence, the KV cache. A CPU has a lot of memory but not much bandwidth, so decode speed comes down to how many bytes you read and how fast you read them.

At short context the weights dominate. But for Qwen2.5-7B, 16 sequences of 32K tokens hold 30 GB of f16 cache against 8 GB of 8-bit weights. Past that point attention decides how fast you go. I call it the KV cache wall.

So the question is simple. Does llama.cpp read the KV cache as fast as the hardware allows?

## The setup

An AWS m7i.16xlarge: Sapphire Rapids Xeon 8488C, 32 cores, DDR5, shared with other tenants. Qwen2.5-7B-Instruct, 32 threads, llama.cpp at `9a576d6`.

llama.cpp uses 8-bit (Q8_0) weights and an f16 or 8-bit cache. For several sequences I use one cache per sequence (`-no-kvu`), not the unified cache that `llama-server` uses by default. That matters later.

As a reference I also timed vLLM's CPU attention kernel (v0.35.0) on the same machine. It uses bf16 weights and a bf16 cache, and AMX. So it's the same model and machine, but different weight and cache formats and a different attention implementation. I use it to show what this machine can do, not as a like-for-like race.

These are pilot runs. Restarts vary by up to 10%, so compare within a row. A fuller run on bare metal is next. (Done: see [Part 2]({% post_url 2026-12-20-kv-cache-wall-cpu-part-2 %}).)

## How I measured KV bandwidth

STREAM's triad reaches 188 GB/s on this VM. That's my reference.

llama.cpp doesn't time attention on its own, so I estimated it. A decode step at very short context is almost all weight reading: 41.7 ms for 8.1 GB, so about 194 GB/s. Then, for a long-context step:

- estimated attention time = step time - 41.7 ms
- effective KV bandwidth = KV cache bytes per step / estimated attention time

The bytes are the logical size of the cache in its own format. So this is how fast the code gets through the cache, including conversion, math and synchronization. It's not a measurement of DRAM traffic. Some reads may come from cache, and the subtraction also picks up other work that grows with context, so it understates attention speed a bit.

For vLLM I called the attention kernel directly for all 28 layers and timed it.

| | Effective KV bandwidth |
|---|---|
| llama.cpp, f16 cache | 17-55 GB/s |
| llama.cpp, 8-bit cache | about 6 GB/s |
| vLLM kernel, bf16 cache, AMX | 153-208 GB/s |

The weights are fine. They stream at about 194 GB/s, close to the STREAM reference. The cache is the problem.

Wait, 208 GB/s is above STREAM's 188? STREAM's triad also writes. A read-only stream can go faster, and the weights reach 194. My read is that 208 is a read-only rate, not a broken measurement. The bare-metal run will measure read-only bandwidth directly. (It did: the bare-metal Xeon reads at up to 241 GB/s, so a read-only rate above STREAM's triad is expected.)

## Three sources of inefficiency

1. Threads get whole heads: llama.cpp has a fast decode path that splits the KV range across threads and merges the partial results at the end. But it only runs for one sequence with an f16 or f32 cache. Quantized caches and batches of sequences fall back to giving each thread whole query heads. With one sequence that's 28 heads for 32 threads, so 4 threads sit idle and each of the others works through a full KV range alone.
2. Grouped heads repeat the same work: Qwen2.5-7B uses grouped-query attention, where 7 query heads share each KV head. llama.cpp processes each query head on its own, so each KV row is loaded and converted separately by 7 heads. Some of those loads may hit in L2 or the last-level cache rather than DRAM. The bare-metal run will count actual memory traffic. (It did: each KV byte comes from DRAM once. The repeated reads hit in cache, so the cost is computation, not traffic.)
3. Per-row conversion: every f16 row is converted to f32 before the math, and quantized rows are dequantized. vLLM's kernel feeds bf16 into AMX tiles.

## Two fixes

Neither fix adds approximation. They change how the work is ordered, not the math. The order of floating-point additions can change, so results can differ in the last bits, as with any change to a parallel reduction.

Fix A lets the split path run for every cache type where K and V match, and for several sequences. It's about 35 lines. The path, the per-chunk kernel and the merge were already there.

Fix B turns the loop around for f16 caches. For each KV head it loads a tile of 32 K and V rows once, converts them, and uses the tile for all 7 query heads. Scores are computed four rows at a time, and P*V for up to eight heads at once, in registers.

![Before Fix B, each of the 7 query heads in a group loads and converts the same K/V rows on its own. After Fix B, one tile of 32 rows is converted once and shared by all 7 heads.](/assets/img/kv-cache-wall/gqa-fix-b.svg)

Here is end-to-end decode, tokens/s summed over all sequences:

| Workload | KV cache | Original | Fix A | A+B | Best |
|---|---|---|---|---|---|
| 1 sequence, 16K | q8_0 | 8.1 | 14.5 | - | 1.78x |
| 4 sequences, 8K | q8_0 | 26.9 | 40.6 | - | 1.51x |
| 1 sequence, 16K | f16 | 17.6 | 16.4 | 19.6 | 1.11x |
| 4 sequences, 8K | f16 | 26.2 | 47.7 | 62.0 | 2.37x |
| 16 sequences, 2K | f16 | 122.8 | 164.9 | 211.3 | 1.72x |

Fix B only applies to f16. For one f16 sequence, Fix A doesn't change the code path (it was already split), so the dip from 17.6 to 16.4 is run-to-run noise. These rows come from different sessions than the 16.4 and 8.2 at the top, which is why the numbers differ a little.

Now look at the last two rows. 4 x 8K and 16 x 2K hold exactly the same number of cached tokens, 32,768. But the gain is 2.37x for one and 1.72x for the other. Why? My read is the first source of inefficiency. With 16 sequences, the original code has 16 x 28 = 448 (sequence, head) rows to hand out to 32 threads, so every thread is busy anyway. With 4 sequences it has only 112, each a long 8K range. So Fix A has more to fix at 4 x 8K. How much data you cache isn't the whole story. How it's split across sequences and threads matters too.

## What Fix B adds on its own

Fix B is my upstream PR, so here is its share separately. On the Xeon, on top of Fix A:

| Workload | Fix A | A+B | Gain from B |
|---|---|---|---|
| 1 sequence, 16K | 16.4 | 19.6 | 1.20x |
| 4 sequences, 8K | 47.7 | 62.0 | 1.30x |
| 16 sequences, 2K | 164.9 | 211.3 | 1.28x |

End-to-end numbers include the weights, which Fix B doesn't touch. Timing attention alone shows more. On an Apple M4 with 4 threads, same model shape, f16 cache, median of 3 runs:

| Workload | Fix A | A+B | Attention speedup |
|---|---|---|---|
| 1 sequence, 16K | 278.6 ms | 95.3 ms | 2.92x |
| 4 sequences, 8K | 369.0 ms | 172.3 ms | 2.14x |
| 16 sequences, 2K | 298.4 ms | 158.2 ms | 1.89x |

Different machine, so don't compare these numbers with the Xeon tables. But they point the same way.

At 4 sequences of 8K on the Xeon, effective KV bandwidth goes from 17 GB/s with the original code to 45 with Fix A and 82 with both. That's 4.8x. It's still about half of vLLM's kernel. My read is that the rest is the f16-to-f32 conversion and the lack of AMX, but I haven't tested it yet.

## Tests and upstream

llama.cpp's full flash-attention test suite passes with both fixes, all 6,231 cases on the Xeon. On my Mac I also broke the new kernel on purpose, to check the tests reach it. 402 cases failed.

I proposed both fixes to llama.cpp in [an RFC](https://github.com/ggml-org/llama.cpp/issues/34862). They're now up as PRs: [Fix A](https://github.com/ggml-org/llama.cpp/pull/35106) and [Fix B](https://github.com/ggml-org/llama.cpp/pull/35128). If you run llama.cpp on CPUs with long contexts or several sequences, numbers from your hardware on either PR would help.

One limit, which the RFC also says: neither fix covers the unified cache that `llama-server` uses by default. With it, several sequences reach attention through a different path.

## What's next

[Part 2]({% post_url 2026-12-20-kv-cache-wall-cpu-part-2 %}) covers the first two items below. Before that:

- A full run on a bare-metal Xeon: attention timed on its own, every thread count, hardware counters for the actual memory traffic, and repeated runs with confidence intervals.
- Testing why vLLM is still 2x faster. A bf16 cache in llama.cpp and vLLM's kernel without AMX should tell.
- Fix A at low thread counts. On an Apple M4 it's 1.08-1.19x faster on 2-6 threads but 0.89x on 10, once the slower efficiency cores join in.

Reducing the size of the KV cache doesn't guarantee faster decoding. How threads divide the work, how often they repeat it, and what they do with each row matter just as much. On this Xeon, changing those took four sequences of 8K from 26.2 to 62.0 tokens/s, with the same model, cache precision and hardware.

There's still a 2x gap to vLLM.
