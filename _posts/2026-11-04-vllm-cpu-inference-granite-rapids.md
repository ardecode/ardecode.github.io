---
layout: post
title: "620 Tokens per Second, No GPU. Tuning vLLM on CPUs"
date: 2026-11-04
categories: [LLM, Inference, Benchmarking]
search_title: "Tuning vLLM CPU inference on Intel Granite Rapids"
description: "Ten vLLM runs on 32 vCPUs. I changed the KV cache, prompt chunking, sequence limits and thread placement, then checked P95 time to first token."
image: "/assets/img/share/vllm-cpu-inference-granite-rapids.png"
image_alt: "620 tokens/s · 32 vCPUs and 128 concurrent users"
read_next: ["hugepages-cpu-inference", "vllm-cpu-backend-bugs"]
last_modified_at: "2026-12-24T12:55:00-08:00"
excerpt: "I got 620 tokens/s on 32 Granite Rapids vCPUs with 128 users, which worked out to less than 5 tokens/s per user."
---

I was getting 620 output tokens/s running a 3B model in vLLM on 32 Granite Rapids vCPUs. I had 128 concurrent users, each sending about 2,048 tokens and generating 256. Dividing 620 by 128 gives me less than 5 tokens/s per user, with a P95 time to first token (TTFT) of 4.7 seconds.

For summarization I could live with that since 95% of requests finished in about 31 seconds. For chat I wanted to see how much I could bring down TTFT at 64 users and what I'd give up in throughput.

At 64 users the defaults gave me 581 tokens/s with a P95 TTFT of 2 seconds. With the settings I ended up using, throughput dropped to 548 to 554 tokens/s and P95 TTFT came down to 1.6–1.8 seconds. Across the 10 runs the largest differences I saw involved KV cache capacity, prompt chunking and CPU affinity.

> **Update, 14 Nov 2026:** The `KMP_BLOCKTIME=0` in this post never reached the process that runs the model. When vLLM binds threads to CPUs, as it did in the completed runs, v0.20.0 writes its own `KMP_BLOCKTIME=1`, `KMP_AFFINITY` and `OMP_NUM_THREADS` into the worker, whatever you export. RUN-07, 09 and 10 therefore used 1 ms, the same as the baseline. The comparison in section 4 measures run-to-run variation. The other findings don't depend on it. Details in [the follow-up post]({% post_url 2026-11-14-vllm-cpu-backend-bugs %}).

## Setup

- Host: dual-socket Intel Xeon 6730P (Granite Rapids), 32 cores per socket, SMT on. Socket 0 is CPUs 0–31 with siblings 64–95. Socket 1 is CPUs 32–63 with siblings 96–127. AMX with BF16, AVX-512.
- Kubernetes (MicroK8s). The vLLM pod gets a hard quota: 32 vCPUs and 64 GiB RAM, requests equal to limits.
- vLLM v0.20.0, CPU backend, with Intel OpenMP (`libiomp5`) and oneDNN.
- Model: [Ministral-3-3B-Base-2512](https://huggingface.co/mistralai/Ministral-3-3B-Base-2512) in bfloat16, about 7.2 GB of weights.
- Workload: about 2,048 tokens in, 256 tokens out. Results below are at 64 and 128 concurrent streams.
- Load generator: [AIPerf](https://github.com/ai-dynamo/aiperf), with a warmup before each run.

## The ten runs

RUN-01 is the vanilla deployment. "KV" is `VLLM_CPU_KVCACHE_SPACE` in GiB, "seqs" is `--max-num-seqs`, "batched" is `--max-num-batched-tokens`.

| Run | Users | Config | Throughput | TTFT P50 | TTFT P95 | Req latency P95 |
|---|---|---|---|---|---|---|
| 01 | 64 | KV=4, seqs=256, batched=default | 581.03 tok/s | 514.6 ms | 2,003.2 ms | 15.96 s |
| 02 | 64 | KV=20, seqs=64, batched=2048 | 547.34 tok/s | 670.7 ms | **1,604.7 ms** | 17.35 s |
| 03 | 64 | KV=20, seqs=128, batched=1024 | 514.56 tok/s | 693.8 ms | 2,918.9 ms | 19.71 s |
| 04 | 64 | KV=20, seqs=256, batched=2048 | 531.18 tok/s | 615.9 ms | 3,054.3 ms | 17.37 s |
| 05 | 64 | KV=20, seqs=64, batched=default | 516.46 tok/s | 757.9 ms | 2,989.6 ms | 17.85 s |
| 06 | 64 | 02 + `KMP_AFFINITY`, `OMP_PROC_BIND` | hung in warmup | | | |
| 07 | 64 | 02 + `KMP_BLOCKTIME=0` | 553.83 tok/s | 776.9 ms | 1,816.2 ms | 16.77 s |
| 08 | 64 | 07 + threads bound to CPUs 0–30 | 552.85 tok/s | 734.2 ms | 2,967.2 ms | 16.77 s |
| 09 | 128 | KV=35, seqs=128, batched=2048, blocktime 0 | **620.04 tok/s** | 1,702.4 ms | 4,726.1 ms | 30.75 s |
| 10 | 64 | same config as 09 | 548.18 tok/s | 948.3 ms | 1,808.1 ms | 16.91 s |

I used RUN-02 as the starting point for most of the individual comparisons since I changed several settings going from RUN-01 to RUN-02.

## 1. Give the KV cache enough room

On the CPU backend I specify the KV cache size in GiB with `VLLM_CPU_KVCACHE_SPACE`. The baseline used 4 GiB. To estimate how many of my 64 requests would fit, I first calculated how many bytes of KV cache the model needs per token.

```
2 (K and V) × 28 layers × 8 KV heads × 128 head dim × 2 bytes = 114,688 bytes
```

At 2048 + 256 = 2304 tokens per request I need 2304 × 114,688 bytes, or exactly 252 MiB. I can fit 16 such requests in 4 GiB, or about 14 allowing 10% for fragmentation. With 64 streams competing for those 14 slots, vLLM can end up preempting requests and recomputing their prefill.

In RUN-02 I increased the allocation to 20 GiB and P95 TTFT dropped from 2,003 ms to 1,605 ms (**−19.9%**). I also changed `max-num-seqs` from 256 to 64 and `max-num-batched-tokens` from the default to 2048, so I can't attribute that entire improvement to cache capacity. RUN-01 still gave me higher throughput and a lower median TTFT.

## 2. Don't slice the prompt

With chunked prefill, `--max-num-batched-tokens` limits how much of a prompt can go through in one engine step. Splitting a long prompt lets the scheduler interleave it with ongoing decode requests. I wanted to measure what that cost on this CPU.

Between RUN-02 and RUN-05 the only setting I changed was the token budget, from 2048 to the default of 512 in this build. Each prompt now took four slices.

- Throughput: 547 → 516 tok/s (−5.6%)
- P95 TTFT: 1,605 → 2,990 ms (+86%)

At 1024 tokens per step in RUN-03, two slices gave me a similar P95 TTFT of 2,919 ms, though I also raised the sequence limit to 128 in that run.

My hypothesis is that splitting the prompt into four steps of 512 tokens incurs the OpenMP synchronization cost four times and gives AMX smaller matrices to work with at each step. I didn't profile the barriers or the GEMMs to separate those costs.

## 3. Don't let in more sequences than you can serve

In RUN-04 I raised `--max-num-seqs` from 64 to 256, keeping everything else from RUN-02 the same. With only 64 users I wouldn't expect the higher limit to change the number of requests admitted, yet P95 TTFT went from 1,605 to 3,054 ms (+90%). I kept `max-num-seqs` at the actual concurrency for this workload. I still don't have an explanation for the difference.

<h2 id="4-kmp_blocktime0-is-not-the-hero">4. Both runs used the same KMP_BLOCKTIME</h2>

Intel OpenMP keeps workers spinning after a parallel region ends for up to `KMP_BLOCKTIME` (200 ms by default). Under a hard 32-vCPU quota those cycles come out of the same budget as the HTTP server and asyncio loop. I exported a value of 0 in RUN-07 to put workers to sleep immediately and compared it with RUN-02.

| | RUN-02 | RUN-07 (`KMP_BLOCKTIME=0`) |
|---|---|---|
| Throughput | 547.34 tok/s | 553.83 tok/s (+1.2%) |
| TTFT P50 | 670.7 ms | 776.9 ms |
| TTFT P95 | 1,604.7 ms | 1,816.2 ms (+13%) |

> **Update** I measured 1% higher throughput and 13% worse P95 TTFT. When I checked the worker settings later, I found vLLM had replaced `KMP_BLOCKTIME=0` with `1`. Both runs used 1 ms, so the difference is run-to-run variation. I still haven't measured the comparison I intended to make between 200 ms and 0 ms or established whether `KMP_BLOCKTIME=0` helps under a CPU quota.

## 5. Stay off core 0

In RUN-06 I set `KMP_AFFINITY` and `OMP_PROC_BIND`. The server hung during the warmup GEMM. I initially suspected an interaction between affinity and the cgroup CPU quota, but didn't isolate the cause.

> **Update:** I couldn't confirm whether binding was enabled for RUN-06, which hung before I could collect results. If it was, as in RUN-02, vLLM replaced my `KMP_AFFINITY` with its own, and the worker got vLLM's affinity plus my `OMP_PROC_BIND`. If it was off, both of mine reached the worker. Either way, I still don't know what hung.

For RUN-08 I used `VLLM_CPU_OMP_THREADS_BIND="0-30"` to pin 31 threads to physical cores 0–30 on socket 0. With `auto`, vLLM had picked CPUs 64–94, the SMT siblings of those same cores.

I measured identical throughput (553 vs 553 tok/s), but P95 TTFT increased from 1,816 ms to 2,967 ms (**+63%**). One difference worth checking is the work Linux schedules on CPU 0, including timer ticks, network softirqs (`ksoftirqd`) and containerd I/O. If the worker on CPU 0 gets interrupted, the other 30 threads can end up waiting at the next barrier.

I didn't collect `/proc/interrupts` to verify that explanation. Given the +63% I measured, I'd keep `auto` on this machine and test a binding that excludes CPU 0 before pinning manually.

## 64 users or 128?

With a 35 GiB KV cache and `max-num-seqs=128` in RUN-09 I reached 620 tok/s at 128 users. I reused that configuration at 64 users in RUN-10 to see if I could serve both loads without redeploying.

Compared with RUN-07 at 64 users, P95 TTFT was similar (1,808 vs 1,816 ms), throughput was 1% lower and P50 was higher (948 vs 777 ms). I then compared RUN-09 and RUN-10 to see what the additional 12% aggregate throughput at 128 users cost each user.

| | 64 users (RUN-07) | 128 users (RUN-09) |
|---|---|---|
| Throughput | 553.83 tok/s | 620.04 tok/s |
| TTFT P50 | 777 ms | 1,702 ms |
| TTFT P95 | 1,816 ms | 4,726 ms |
| Tokens/s per user (throughput ÷ users) | ~8.7 | ~4.8 |
| P95 request latency, 256 tokens out | 16.77 s | 30.75 s |
| Failed requests | 0 | 0 |

I calculated the per-user rate by dividing throughput by concurrency. I didn't measure ITL here. For chat I'd run at 64 users to get P95 TTFT under 2 s and 8+ tokens per second per user. For batch summarization or RAG ingestion I'd use 128 if aggregate throughput mattered more than first-token latency.

## Sizing it for another model

For a different model I'd start with the dimensions in its configuration and work out how much of the pod's memory budget I can allocate to the KV cache.

1. KV per token: `2 × layers × kv_heads × head_dim × dtype_bytes`, from the model's `config.json`.
2. KV cache: `ceil(users × (ISL + OSL) × kv_per_token × 1.10 / 1024³)` GiB.
3. Pod memory: `weights + ~6 GiB runtime + KV cache` must fit in the limit.
4. Batched tokens: the next power of two at or above ISL, so a prompt never gets sliced.
5. `max-num-seqs`: your peak concurrency, no more.
6. `OMP_NUM_THREADS`: the vCPU quota. (Update: with vLLM's binding on, it sets the thread count from the bound CPUs and ignores this, which is why `auto` ran 31 threads. It only applies with `VLLM_CPU_OMP_THREADS_BIND=nobind`.)

For this model at 2048/256:

- 64 users: 64 × 252 MiB × 1.1 = 17.3 GiB, round up to 18. I ran 20.
- 128 users: 128 × 252 MiB × 1.1 = 34.7 GiB, so 35.
- Memory at 128 users: 7.2 + 6 + 35 = 48.2 GiB. 15.8 GiB of headroom under 64.

I estimated 6 GiB for the PyTorch allocator, oneDNN scratchpads and AMX buffers. I'd measure that again if I changed the model or runtime.

## The config

The vLLM part of the final pod:

```yaml
args:
  - --dtype=bfloat16
  - --max-model-len=4096
  - --max-num-seqs=128
  - --max-num-batched-tokens=2048
  - --disable-sliding-window
  - --enable-prefix-caching
env:
  - name: OMP_NUM_THREADS
    value: "32"
  - name: VLLM_CPU_KVCACHE_SPACE
    value: "35"
  - name: KMP_BLOCKTIME
    value: "0"
  - name: VLLM_ENGINE_ITERATION_TIMEOUT_S
    value: "600"
resources:
  requests: { cpu: "32", memory: 64Gi }
  limits:   { cpu: "32", memory: 64Gi }
```

Plus a `nodeSelector` on `feature.node.kubernetes.io/cpu-cpuid.AMXBF16: "true"` so it only lands on AMX nodes.

> **Update:** In v0.20.0 with binding on, `OMP_NUM_THREADS` and `KMP_BLOCKTIME` here have no effect on the worker. vLLM sets both itself. I've left them in so the config matches what was run.

## What I'd do next time

I'd first size the cache for the actual prompt and response lengths. With 64 users I was well over the 4 GiB baseline. I'd then give the scheduler room for a full prompt since splitting it increased tail TTFT by 86% here. I'd set `max-num-seqs` to the expected concurrency and repeat the comparison with 256 on 32 cores to check whether P95 TTFT doubles again. For affinity I'd start with CPU 0 excluded and verify the worker's effective settings, including `KMP_BLOCKTIME`, before collecting any timings.
