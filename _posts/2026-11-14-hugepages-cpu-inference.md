---
layout: post
title: "10x Fewer TLB Misses, 2.5% More Tokens. Hugepages on CPU Inference"
date: 2026-11-14
categories: [LLM, Inference, Benchmarking]
search_title: "Transparent hugepages and vLLM CPU inference on Xeon"
description: "I compared madvise, always and never on Granite Rapids. TLB misses fell 8 to 10x. Decode improved about 2.5%. Time to first token barely moved."
image: "/assets/img/share/hugepages-cpu-inference.png"
image_alt: "10x fewer · TLB misses. Throughput rose 2.5%."
read_next: ["vllm-cpu-backend-bugs", "damon-reclaim-min-age"]
last_modified_at: "2026-12-24T12:55:00-08:00"
excerpt: "I measured up to 10x fewer TLB misses with hugepages on Granite Rapids, which translated to about 2.5% more tokens per second in vLLM."
---

In the [Granite Rapids runs]({% post_url 2026-11-04-vllm-cpu-inference-granite-rapids %}) I had allocated 35 GiB for vLLM's KV cache. Since decode on this workload was memory-bound, I wanted to measure how much time I could save using hugepages for large allocations.

I measured up to **10x fewer TLB misses and about 2.5% more tokens per second**. Throughput improved by 2.4 to 2.6% across `madvise` and `always`, with a similar reduction in inter-token latency. Time to first token stayed within 1%. The Ubuntu image already used `madvise`, so switching the entire machine to `always` bought me very little.

> **Update, 14 Nov 2026:** The `KMP_BLOCKTIME=0` in this setup never reached the vLLM worker. With `auto` binding, v0.20.0 writes `KMP_BLOCKTIME=1` into the worker whatever you export. Every run here had the same value, so the hugepage comparison still holds. But the absolute numbers are for `KMP_BLOCKTIME=1`, not 0. Details in [the follow-up post]({% post_url 2026-11-14-vllm-cpu-backend-bugs %}).

## Why hugepages might matter

The CPU caches virtual-to-physical address translations in the translation lookaside buffer (TLB). With 4 KiB pages that cache covers a few MB of memory, compared to a few GB with 2 MiB hugepages. I estimated how much memory I'd touch in one decode step with 32 users at about 2,200 tokens of context each.

```
KV per token:  2 × 28 layers × 8 KV heads × 128 head dim × 2 bytes = 114,688 bytes
KV per step:   32 × ~2,200 × 114,688 bytes ≈ 8 GB
Weights:       7.2 GB
```

I was reading about 15 GB per step across millions of 4 KiB pages. When the CPU can't find a cached translation it has to walk the page tables, which can add memory reads to an already memory-bound workload.

## Setup

I rented a Granite Rapids instance on AWS for this comparison.

- AWS `c8i.16xlarge` in us-east-2: Intel Xeon 6975P-C (Granite Rapids), 1 socket, 32 cores / 64 vCPUs, 123 GiB RAM. Ubuntu 24.04, kernel 7.0.
- vLLM v0.20.0 CPU image in Docker, pinned to 32 vCPUs (cores 1–16 and their SMT siblings), core 0 left out.
- vLLM's `auto` binding put 15 OpenMP threads on those cores, one per physical core, and reserved one. The last post's setup had 31.
- Model: [Ministral-3-3B-Base-2512](https://huggingface.co/mistralai/Ministral-3-3B-Base-2512), bfloat16, 7.2 GB.
- Same vLLM config as RUN-10 in the last post: `VLLM_CPU_KVCACHE_SPACE=35`, `--max-num-seqs=128`, `--max-num-batched-tokens=2048`, `KMP_BLOCKTIME=0`, prefix caching on. Plus `THP_MEM_ALLOC_ENABLE=1`, which tells PyTorch's CPU allocator to ask for hugepages on large allocations. (Update: the worker actually ran `KMP_BLOCKTIME=1`. See the note at the top.)
- Load: [AIPerf](https://github.com/ai-dynamo/aiperf) 0.13.0 pinned to the other 15 cores. 32 concurrent users, exactly 2,048 tokens in and 256 out, 32 warmup requests, then 320 measured.

I kept vLLM and AIPerf on separate physical cores. On this VM, CPU N and CPU N+32 are SMT siblings on the same physical core.

| Who | CPUs | Physical cores |
|---|---|---|
| vLLM container (`--cpuset-cpus`) | 1–16, 33–48 | 1–16 |
| vLLM OpenMP threads (`auto` binding) | 33–47 | 1–15 |
| Reserved by vLLM | 48 | 16 |
| AIPerf (`taskset -c`) | 17–31, 49–63 | 17–31 |
| OS only | 0, 32 | 0 |

AIPerf and vLLM still shared the socket's L3 cache and memory bandwidth. I kept the client load fixed, dropped the page cache and compacted memory before starting a fresh vLLM container for each run. This let me apply the kernel's transparent hugepage (THP) setting from the first allocation.

| Setting | `enabled` | `defrag` | What it means |
|---|---|---|---|
| never | never | never | No hugepages. Baseline. |
| madvise | madvise | defer+madvise | Hugepages only for memory that asks for them |
| always | always | defer+madvise | Hugepages for any large enough anonymous memory |

I ran each setting three times, rotating the order across the nine runs to reduce the effect of any drift on the machine.

## Results

I averaged the three runs for each setting and included the minimum and maximum throughput so I could compare the variation across runs with the change between settings.

| THP | Throughput | ITL P50 | TTFT P50 | TTFT P95 | Req latency P95 |
|---|---|---|---|---|---|
| never | 128.4 tok/s (128.1–128.6) | 236.7 ms | 2.98 s | 16.08 s | 77.2 s |
| madvise | 131.5 tok/s (131.4–131.7) | 231.0 ms | 2.97 s | 16.02 s | 75.5 s |
| always | 131.8 tok/s (131.4–132.4) | 230.6 ms | 2.98 s | 15.97 s | 75.3 s |

I also checked how much of the allocation actually used hugepages and how often the CPU missed in the TLB.

| THP | Memory on hugepages | dTLB misses per 1,000 instructions |
|---|---|---|
| never | 0 of 47 GiB | 0.62 |
| madvise | 43.3 of 47 GiB (92%) | 0.06 |
| always | 45.9 of 47 GiB (97%) | 0.08 |

Memory on hugepages is `AnonHugePages` from `/proc/<pid>/smaps_rollup`, summed over the container's processes. TLB misses are from `perf stat` over 60 seconds of steady load.

## What the numbers say

With `madvise`, 92% of vLLM's memory was on hugepages compared to 97% with `always`. I checked `AnonHugePages` because enabling THP alone doesn't tell me how much memory the kernel backed with hugepages. TLB misses dropped from 0.62 per 1,000 instructions to 0.06–0.08, an 8 to 10x reduction.

Across the three `never` runs I measured 128.1–128.6 tok/s. All six hugepage runs were in the range of 131.4–132.4 tok/s, with a 2.4% improvement for `madvise` and 2.6% for `always`. The difference between those two settings was within run-to-run variation.

ITL dropped from 236.7 ms to about 231 ms. Over 256 output tokens that accounted for most of the 2.2 to 2.6% improvement in P95 request latency. Both P50 and P95 TTFT stayed within 1% across the three settings.

## Why so small?

I started with 0.62 TLB misses per 1,000 instructions. A 10x drop in that count tells me how many misses I avoided, but it doesn't tell me how long the CPU was stalled waiting for translations. The 2.5% improvement showed up during memory-bound decode. TTFT here was mostly queueing and prefill, where the large matrix multiplications on AMX were compute-bound.

## Does every workload get 2.5%?

With 2,048 tokens in and 256 out, I processed far more tokens during prefill but spent most of the time decoding. At P95 I waited about 16 s for the first token. The remaining tokens took about 255 × 231 ms ≈ 59 s to generate. That explains why the 2.5% throughput improvement translated into a 2.2 to 2.6% reduction in P95 request latency.

I'd expect a similar benefit for long answers and summaries where decode dominates. For classification or extraction with a long prompt and a short response, I'd expect very little given how little TTFT moved. Longer contexts would increase the amount of KV cache read per step and could increase TLB pressure. I haven't tested that yet.
