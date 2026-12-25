---
layout: post
title: "Fixing a DAMON_RECLAIM min_age Bug in the Linux Kernel"
date: 2026-12-03
categories: [Linux, Memory, DAMON]
search_title: "Linux DAMON_RECLAIM min_age and interval auto-tuning"
description: "I set min_age to 2 minutes and the kernel waited about 2.5 hours. I traced the units in DAMON and tested the fix with vLLM."
image: "/assets/img/share/damon-reclaim-min-age.png"
image_alt: "2 minutes · Why DAMON waited 2.5 hours"
read_next: ["hugepages-cpu-inference", "vllm-cpu-backend-bugs"]
last_modified_at: "2026-12-24T12:55:00-08:00"
excerpt: "I set DAMON_RECLAIM to reclaim memory after 2 minutes of inactivity. With interval auto-tuning enabled, the effective minimum age on my vLLM server reached 2.5 hours."
---

I set DAMON_RECLAIM to page out memory that had been idle for 2 minutes on a vLLM CPU server. With interval auto-tuning enabled I got back 0.06 GiB out of about 18 GiB. When I worked through the interval DAMON had picked, my 2-minute setting had become an effective minimum age of about 2.5 hours.

I ran into this while working on CPU inference at Crusoe and sent a patch to change how DAMON_RECLAIM checks the age of a region. The patch is now in the DAMON tree.

## A bit about DAMON

DAMON splits memory into regions and samples accesses to estimate how often each region was touched over an aggregation interval. It also tracks how many intervals the access pattern has stayed roughly the same. A region with zero accesses and a high age is a candidate for reclaim.

The DAMON_RECLAIM kernel module can page out those regions subject to a quota. I used the default `min_age` of 2 minutes.

## So where did 2.5 hours come from?

Since DAMON tracks age in aggregation intervals, DAMON_RECLAIM converted `min_age` to a count of intervals at startup.

```c
.min_age_region = min_age / aggr_interval,
```

With the default aggregation interval of 100 ms, 2 minutes / 100 ms = 1,200 intervals. I had enabled `autotune_monitoring_intervals=Y`, which let DAMON increase the aggregation interval to about 7.5 s on my workload. The threshold stayed at 1,200 intervals.

At that point a region had to stay cold for 1,200 × 7.5 s = 9,000 s, or 2.5 hours, to qualify. My entire test ran for 15 minutes. A memory pressure (PSI) goal can slow reclaim down further, but it can't make a younger region eligible.

Auto-tuning allows the aggregation interval to vary from 100 ms to 200 s. At the upper end the same setting works out to 4,000 minutes. SJ Park, the DAMON maintainer, estimated an effective `min_age` of 40 to 400 minutes on real workloads where the interval settles at a few seconds.

I brought up the low reclaim numbers with SJ when he proposed enabling auto-tuning by default in DAMON_RECLAIM. I then reproduced the problem and tested a fix.

## The fix

DAMON already has an `age_ms` filter that evaluates age using the current aggregation interval. I made two changes to DAMON_RECLAIM.

1. I set `min_age_region` to 0.
2. I added an `age_ms` filter that skips regions younger than `min_age`.

The change took 21 lines in `mm/damon/reclaim.c`. With a fixed interval the comparison stays the same. When the interval changes, the filter continues to check against the requested 2 minutes.

SJ reviewed it, made a few small edits and applied it to damon/next. [Patch and review on lore](https://lore.kernel.org/20261130-damon-reclaim-age-ms-v1-1-595659163211@crusoe.ai).

## Testing the patch

I tested the patch on a 16 vCPU VM with 62 GiB of RAM using a large cold anonymous buffer and 1 GiB of hot memory. I ran DAMON_RECLAIM for 10 minutes with auto-tuning enabled, `min_age` set to 120 s and watermarks forced active.

| Kernel | Cold buffer | What happened |
|---|---|---|
| Unpatched | 8 GiB | Not a single region tried. Nothing paged out. |
| Unpatched | 48 GiB | Same. |
| Patched | 48 GiB | Nothing until 181 s, then steady pageout. About 1 GiB by 600 s. |

The time quota limited the patched run to about 1 GiB of reclaim.

## What about vLLM?

We went back to the original vLLM CPU workload with a 3B model and 32 concurrent users. For this comparison we configured a DAMON pageout scheme through sysfs using `damo` and the same `age_ms` filter. We didn't run the patched kernel module on vLLM.

We ran each configuration 4 times, using no DAMON as the baseline. With the original age check we saved 0.06 GiB out of 18.4 GiB. With the filter we saved about 1.8 GiB per server at a cost of 0.2% in throughput and 0.3% in inter-token latency. We read very little back from swap.

SJ also suggested setting the minimum age directly to 2 aggregation intervals. We saved about 2.5 GiB that way, but throughput dropped by 0.7% and we read about 10× as much data back from swap. At the tuned interval those 2 intervals amounted to about 15 seconds, short enough to page out memory vLLM still accessed occasionally.

## The PSI brake doesn't work with MGLRU

We set a memory PSI goal for each DAMON configuration. If vLLM stalls waiting to read a page back from swap, I'd expect memory PSI to increase and DAMON to reduce its reclaim quota.

With the multi-gen LRU (MGLRU), the default on our Debian VMs, PSI stayed at 0.00% in every run. Even with the workaround we saw 0 despite about 8,000 major faults per run and 0.028 GiB read back from swap. DAMON's quota stayed at its maximum about 77% of the time across all three configurations.

For a swap-in to count as a memory stall here, the page has to have been marked as part of the working set when it was reclaimed. With MGLRU the pages DAMON reclaimed didn't carry that mark, so PSI missed the stalls.

To check this we switched to the classic LRU at runtime (`echo n > /sys/kernel/mm/lru_gen/enabled`) and repeated the workaround and filter tests 4 times each.

| | Workaround<br>MGLRU | Workaround<br>classic | age_ms<br>MGLRU | age_ms<br>classic |
|---|---|---|---|---|
| Throughput | −0.7% | −0.3% | −0.2% | −0.1% |
| RSS saved | 2.54 GiB | 1.70 GiB | 1.80 GiB | 1.55 GiB |
| Swap read back | 0.028 GiB | 0.003 GiB | 0.003 GiB | 0.002 GiB |
| PSI (some) | 0.00% | 0.002% | 0.00% | 0.002% |
| Quota at max | 78% | 24% | 78% | 51% |

With the classic LRU, PSI picked up 10 to 30 ms of stalls per run, enough for the goal to reduce reclaim. The throughput cost of the workaround dropped by more than half and swap-ins fell about 10×, bringing them down to the level we saw with the filter.

The `age_ms` filter gave us similar results with both LRUs because it excluded memory younger than 2 minutes before PSI had to intervene. That's why I'd use the filter as the default. On a system running MGLRU I'd also compare swap-ins with PSI directly. Looking only at memory saved, I'd have picked the 2-interval workaround and missed the extra reads from swap.
