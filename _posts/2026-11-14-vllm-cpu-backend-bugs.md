---
layout: post
title: "My KMP_BLOCKTIME=0 Never Reached the Worker. Four Bugs in vLLM's CPU Backend"
date: 2026-11-14
categories: [LLM, Inference, vLLM]
search_title: "vLLM CPU worker bugs in OpenMP, NUMA and memory sizing"
description: "KMP_BLOCKTIME was 0 in the launcher and 1 in the worker. I checked how vLLM sets OpenMP variables and sizes memory in containers."
image: "/assets/img/share/vllm-cpu-backend-bugs.png"
image_alt: "0 ms → 1 ms · KMP_BLOCKTIME in the launcher and worker"
read_next: ["vllm-cpu-inference-granite-rapids", "hugepages-cpu-inference"]
last_modified_at: "2026-12-24T12:55:00-08:00"
excerpt: "I exported KMP_BLOCKTIME=0 for two sets of CPU benchmarks and later found that vLLM had set it to 1 ms in the worker running the model."
---

I had exported `KMP_BLOCKTIME=0` for my vLLM CPU benchmarks. While going through the source after the [Granite Rapids post]({% post_url 2026-11-04-vllm-cpu-inference-granite-rapids %}) and the [hugepages post]({% post_url 2026-11-14-hugepages-cpu-inference %}), I found that the worker running the model would have used `KMP_BLOCKTIME=1` in that version.

I went through the worker startup code to see which of my settings actually made it to the model process and how vLLM decided how much memory it could allocate. I found four issues.

1. Your `KMP_BLOCKTIME` and `KMP_TPAUSE` are replaced in the worker.
2. In a container, page cache is counted as used memory, so vLLM can refuse to start.
3. With more than one worker, each one reserves memory as if it had the container to itself.
4. A NUMA fallback is picked at startup and then ignored.

I reproduced issues 1 and 2 on small AWS instances and opened a PR for each. For 3 and 4 I wrote unit tests and submitted both fixes in a separate PR.

## 1. Your KMP_* settings don't reach the worker

When vLLM binds threads to CPUs, it sets `KMP_AFFINITY` and `OMP_NUM_THREADS` before starting the worker so Intel OpenMP knows which CPUs to use and how many threads to run. In the CPU Docker image with default binding, the same code also overwrote my `KMP_BLOCKTIME` and `KMP_TPAUSE` settings every time it started the worker.

With `VLLM_CPU_OMP_THREADS_BIND=nobind` my settings passed through unchanged.

I initially checked `/proc/<pid>/environ`, but most of the environment was missing once vLLM renamed the process to `VLLM::Worker`. Setting `KMP_SETTINGS=1` got Intel OpenMP to print the values each process actually used. I started the nightly CPU image on a c7i.2xlarge with `KMP_BLOCKTIME=0 KMP_TPAUSE=1 KMP_SETTINGS=1`.

| Process | As shipped | With the fix |
|---|---|---|
| API server | `KMP_BLOCKTIME=0ms`, `KMP_TPAUSE=1` | same |
| EngineCore | `KMP_BLOCKTIME=0ms`, `KMP_TPAUSE=1` | same |
| Worker | `KMP_BLOCKTIME=5ms`, `KMP_TPAUSE=0` | `KMP_BLOCKTIME=0ms`, `KMP_TPAUSE=1` |

The two processes outside the model worker picked up my values. The worker picked up vLLM's values. I saw the same behavior on v0.33.0. For v0.20.0, which I used in the previous two posts, I checked the source and found it writes `1` in place of `5`. I didn't measure that version directly.

In section 4 of the Granite Rapids post I thought I was comparing `KMP_BLOCKTIME=0` with the default. Both runs used 1 ms and my exported `OMP_NUM_THREADS` didn't apply either. In the hugepages post every run used the same 1 ms, so the comparison across page sizes still holds. I've updated both posts to explain which results were affected.

In [vllm-project/vllm#67726](https://github.com/vllm-project/vllm/pull/67726) I kept vLLM's handling of `KMP_AFFINITY` and `OMP_NUM_THREADS` and changed it to supply defaults for `KMP_BLOCKTIME` and `KMP_TPAUSE` only when unset. I still need to benchmark `KMP_BLOCKTIME=0` with the worker actually using it.

## 2. Page cache counted as used memory

I reproduced the second issue on a c7i.4xlarge with Qwen2.5-7B, a 24 GiB container limit and a 4 GiB KV cache. Loading the weights leaves a copy of the files in the Linux page cache. The container gets charged for that memory even though the kernel can reclaim clean file pages as the KV cache grows.

vLLM subtracted everything charged to the container from its memory limit. I checked the breakdown immediately after loading the model.

```
charged to the container   23.4 GiB
  real memory              18.7 GiB   (mostly the weights)
  page cache                4.6 GiB   (the weight files, read from disk)
```

Using the unrounded counters vLLM reported 0.56 GiB free (24.0 GiB limit and 23.4 GiB used in the rounded figures) and refused to start.

```
ValueError: Available memory on node 0 (0.56/24.0 GiB) on kv cache allocation is less than requested memory for kv (4.0 GiB).
```

Including the page cache brought the estimate to about 5.3 GiB, enough for the 4 GiB I requested. With the fix, vLLM started with room for 74,880 tokens. I sent 16 requests of about 3.5k tokens each, or about 59k tokens of KV in total. All 16 completed without an out-of-memory kill and the page cache dropped to 0.8 GiB as the KV cache filled up.

I also checked what would happen if I counted only the inactive file list as available, as `docker stats` does. Right after loading, 3.4 of the 4.6 GiB was still on the active list. That would have left me with about 1.8 GiB available. In [vllm-project/vllm#67727](https://github.com/vllm-project/vllm/pull/67727) I accounted for both lists, matching what vLLM already did without a container limit.

## 3. Workers over-reserve the container's memory

With tensor parallelism set to 2 on a two-socket machine I can run one worker per socket. Each worker takes the smaller of its socket's memory and the container limit, then applies `gpu_memory_utilization` (0.9 by default). With two workers I can end up reserving 90% of the same container limit twice. I used two sockets with 96 GiB each and a 64 GiB container limit to reproduce the calculation.

```
worker 0:  0.9 × 64 GiB = 57.6 GiB
worker 1:  0.9 × 64 GiB = 57.6 GiB
together:                 115.2 GiB, in a 64 GiB container
```

Since each worker sizes its KV cache against its own reservation, the server can start successfully and run out of memory later as both caches fill. I split the limit between the workers first, giving each 32 GiB and a reservation of 0.9 × 32 = 28.8 GiB. The single-worker case stays the same.

I didn't have a two-socket machine for this test. I reproduced the numbers above in a unit test on v0.33.0.

## 4. A NUMA fallback that's picked and then ignored

The worker checks memory when it makes its initial reservation and again when it sizes the KV cache. On IBM s390x the NUMA identifier reported for a CPU can be a hardware ID. I used the case where the CPUs report 7 and only node 0 has memory to check whether both lookups use the same node.

1. Startup sees node 7 has no memory, logs "Falling back to memory node 0", and reserves 90% of node 0. Fine.
2. The KV cache step forgets that and asks about node 7 again. Node 7 doesn't exist, so vLLM quietly uses the whole machine's numbers instead.

In that case the reservation comes from node 0, the free-memory estimate covers the whole machine and the error message names node 7. With one memory node I'd expect little difference in the numbers, though the error would point me to the wrong place. With multiple nodes the estimate can exceed what's available to the worker.

My unit test recorded `[0, 7]` for the two lookups on v0.33.0. Keeping the node chosen at startup for the second lookup took about ten lines and gave me `[0, 0]`.

Both issues 3 and 4 were in the same file, so I submitted them together in [vllm-project/vllm#67747](https://github.com/vllm-project/vllm/pull/67747). Before the change the tests failed with 115.2 GiB reserved under a 64 GiB limit and `[0, 7]` for the node lookups. Both passed with the fix.

## Where it stands

| Bug | Reproduced | PR |
|---|---|---|
| 1. KMP_* replaced in the worker | Yes, v0.33.0 and nightly | [#67726](https://github.com/vllm-project/vllm/pull/67726), open |
| 2. Page cache counted as used | Yes, v0.33.0 | [#67727](https://github.com/vllm-project/vllm/pull/67727), open |
| 3. Workers over-reserve memory | Unit test | [#67747](https://github.com/vllm-project/vllm/pull/67747), open |
| 4. NUMA fallback ignored | Unit test | [#67747](https://github.com/vllm-project/vllm/pull/67747), same PR as 3 |

The AWS runs together cost me under a dollar. The check I'd add before running another CPU benchmark is `KMP_SETTINGS=1` so I can compare the settings printed by the model worker with the ones I exported.
