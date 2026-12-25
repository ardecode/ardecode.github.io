---
layout: post
title: "Long Prompts Broke My SLO. INT4 Made It Worse."
date: 2026-10-05
categories: [LLM, Inference, Benchmarking]
search_title: "Long prompts, INT4 and time to first token on H100"
description: "I measured INT4 and BF16 on two H100s. At the same 10.5 ms per output token, only one workload met my 500 ms first-token budget."
image: "/assets/img/share/long-prompts-break-ttft-slo.png"
image_alt: "10.5 ms/token · Two workloads. One met the latency target."
read_next: ["aiperf-cpu-governor-ttft", "vllm-cpu-inference-granite-rapids"]
last_modified_at: "2026-12-24T12:55:00-08:00"
excerpt: "I got 10.5 ms per output token on two H100s with both workloads, but only the one generating twice as many tokens met my first-token latency budget."
---

I ran Laguna-XS.2 on two H100s with a 500 ms budget for p90 time to first token (TTFT) at 64 concurrent requests. With 500 tokens in and 2,000 out I was getting the first token in 326 ms. Changing the workload to 1,000 tokens in and 1,000 out took that to 547 ms, even though I was generating half as many tokens.

I was getting 10.5 ms per output token in both cases with INT4. To understand why only the workload with the longer responses met my service level objective (SLO), I compared how much time I spent waiting for the first token and how quickly I generated the remaining ones across both INT4 and BF16.

## Setup

- Model: poolside/Laguna-XS.2, a 33B MoE with 3B active (256 + 1 experts, 40 layers: 30 sliding-window attention, 10 global). INT4 and BF16 versions, FP8 KV cache.
- Hardware: 2× H100 NVL, no NVLink between them.
- Software: vLLM 0.25.1 and AIPerf 0.6.0. Chunked prefill, prefix caching and torch.compile on for every run.
- Topologies: TP=2, PP=2, DP=2 (two independent vLLM processes, round-robin) and TP=2 with expert parallel.
- Load: fixed concurrency at 1, 4, 8, 16, 32 and 64. temperature 0.7, top_k 20, seed 42.
- SLO: TTFT p90 ≤ 500 ms and TPOT p90 ≤ 40 ms/token.

I tested both precisions from 200/200 chat up to 64,000-token prompts. DP=2 performed best on most workloads. My read is that TP and EP pay for communication over PCIe without NVLink, whereas the two DP processes run independently.

## The comparison

I started with INT4 and DP=2 at concurrency 64 and compared p90 time per output token (TPOT) alongside TTFT. I counted throughput as goodput only when both latency targets were met.

| Workload | ISL / OSL | TTFT p90 | TPOT p90 | Meets SLO? |
|---|---|---|---|---|
| Balanced | 1000 / 1000 | 547 ms | 10.5 ms | No |
| Decode-heavy | 500 / 2000 | 326 ms | 10.5 ms | Yes |

Decode-heavy met the SLO through concurrency 64 and gave me 6.11k tokens/s. Balanced crossed the TTFT limit after concurrency 32, where its goodput peaked at 3.70k tokens/s.

## Why doesn't a longer output raise TPOT?

I used the following approximation to reason about TPOT.

`TPOT ≈ decode step time (depends on active batch size) + prefill interference`

Each decode step generates one token per running request. With AIPerf keeping 64 requests in flight, I had about the same number decoding at any point in both runs. Generating 2,000 tokens requires more steps per request, but it doesn't by itself make each step take longer.

I also have to read the KV cache for each request. Balanced starts decoding at 1,000 tokens of context and finishes at 2,000, averaging about 1,500. Decode-heavy starts at 500 and finishes at 2,500, which also averages 1,500. On short chat with 200 in and 200 out, the average context was around 300 and TPOT dropped to 9.7 ms.

I wouldn't generalize this to a fixed arrival rate. A request generating 2,000 tokens occupies the GPU for longer, which can reduce available capacity and increase queueing. Holding concurrency fixed keeps that effect out of this comparison.

## Why does a longer prompt raise TTFT?

`TTFT ≈ queue wait + prefill + overhead`

At concurrency 64 each new request has to wait for scheduling and go through prefill before I get the first token. Doubling the prompt from 500 to 1,000 tokens increased TTFT from 326 ms to 547 ms. That's a 68% increase, short of 2× since some of the time is independent of prompt length.

If I grouped 1000/1000 and 500/2000 by total token count, I'd miss the distinction that mattered for the 500 ms budget. Every input token has to be processed before the first output token arrives.

## INT4 doesn't help where it counts

I repeated the comparison with BF16 to see how much of that 547 ms depended on precision.

| Workload | ISL / OSL | TTFT p90 | TPOT p90 | Meets SLO? |
|---|---|---|---|---|
| Balanced | 1000 / 1000 | 290 ms | 15.7 ms | Yes |
| Decode-heavy | 500 / 2000 | 245 ms | 15.9 ms | Yes |

On Balanced, switching to BF16 increased TPOT from 10.5 to 15.7 ms/token but reduced TTFT from 547 to 290 ms. Both workloads now met the SLO at concurrency 64, and Balanced reached 4.14k tokens/s of goodput compared to 3.70k with INT4. I then compared the best topology for each metric across the full sweep at concurrency 64.

| Workload | ISL / OSL | TTFT p90 (INT4 / BF16) | Throughput (INT4 / BF16) |
|---|---|---|---|
| Short chat | 200 / 200 | 183 / 146 ms | 6.49k / 4.62k tok/s |
| Balanced | 1000 / 1000 | 547 / 290 ms | 6.04k / 4.14k tok/s |
| Decode-heavy | 500 / 2000 | 326 / 245 ms | 6.11k / 4.09k tok/s |
| Prefill-heavy | 6000 / 100 | 1.08 / 0.77 s | 2.24k / 2.08k tok/s |
| Mixed long-context | 5000 / 500 | 809 / 733 ms | 4.53k / 3.37k tok/s |
| Extreme prefill | 16000 / 100 | 2.46 / 1.16 s | 1.03k / 841 tok/s |
| Ultra prefill | 64000 / 100 | 59.8 / 56.4 s | 69.6 / 75.6 tok/s |

BF16 had lower TTFT on every shape I tested. INT4 improved throughput by 40–50% on workloads with substantial decode, but the gain dropped to 8% on prefill-heavy (6000/100). At 64,000-token prompts BF16 also had higher throughput.

Once I applied the SLO, INT4 gave me higher goodput on short chat and decode-heavy. BF16 did better on Balanced, mixed long-context (967 vs 619 tokens/s) and extreme prefill. On prefill-heavy the two were close (426 vs 414 tokens/s). Once prompts exceeded about 1,000 tokens, I generally got the same or lower goodput with INT4.

My interpretation is that the difference comes from how INT4 weights are used on H100. Its tensor cores support FP8, INT8, FP16 and BF16 natively, so the 4-bit weights in this path have to be unpacked to a higher precision for the matrix multiplications.

During memory-bound decode I save bandwidth reading the weights for every expert the batch uses. During compute-bound prefill the larger matrix multiplications still run at 8- or 16-bit precision and I pay the unpacking cost before the first token. I was already getting 10–16 ms per token against a 40 ms budget, so improving decode further didn't help me meet the TTFT target.

## Why I want to run this on Blackwell

Blackwell supports NVFP4 natively for weights and activations. I'd like to repeat the sweep at the same prompt lengths and concurrency to see whether 4-bit inference can also improve prefill there. I'd compare the prompt length at which p90 TTFT crosses 500 ms.

## What I took away

I now specify input and output lengths separately when reporting goodput. In this comparison, both runs gave me 10.5 ms per output token, but doubling the prompt was enough to put one of them over the first-token budget.
