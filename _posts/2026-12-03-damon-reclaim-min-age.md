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
---

**2 minutes. That's what I set. The kernel waited about 2.5 hours.**

I was running DAMON on a vLLM CPU server to page out memory the worker wasn't using. I set the minimum age to 2 minutes and turned on interval auto-tuning. It reclaimed 0.06 GiB out of 18 GiB. Basically nothing.

The reason turned out to be a unit problem, and I sent a patch for it. It's now in the DAMON tree. I did this work at Crusoe.

## A bit about DAMON

DAMON watches which parts of a process's memory get touched. It splits memory into regions and samples them. At the end of every aggregation interval it knows roughly how often each region was accessed.

Each region also has an age. That's the number of aggregation intervals it has stayed the same. Zero accesses and a high age means cold memory, and cold memory is what you want to page out.

DAMON_RECLAIM is the kernel module that does this. Its main setting is `min_age`, default 2 minutes. Memory idle for longer than that gets paged out, within a quota.

## So where did 2.5 hours come from?

Age is counted in aggregation intervals, not seconds. So DAMON_RECLAIM converts `min_age` to intervals once, when it starts:

```c
.min_age_region = min_age / aggr_interval,
```

The default aggregation interval is 100 ms. 2 minutes / 100 ms = 1,200 intervals. No problem so far.

But with `autotune_monitoring_intervals=Y`, DAMON changes its own intervals while it runs. On my workload the aggregation interval went up to about 7.5 s. Nobody redid the conversion.

Think about this. The threshold is still 1,200 intervals. 1,200 × 7.5 s = 9,000 s, which is 2.5 hours. My test ran 15 minutes. Nothing in it was ever going to be that old.

And it can get worse. Auto-tuning lets the aggregation interval go from 100 ms up to 200 s, so the same "2 minutes" can mean anything up to 4,000 minutes.

This came up when SJ Park, the DAMON maintainer, proposed turning auto-tuning on by default in DAMON_RECLAIM. I'd seen the near-zero reclaim in my runs, told SJ, and went off to prove it and write a fix. SJ's estimate for real workloads, where the interval usually lands at a few seconds, is an effective `min_age` of 40 to 400 minutes.

The memory pressure (PSI) goal can slow DAMON down. It can't make a 2.5 hour threshold any shorter.

## The fix

DAMON already has a filter type that works in real time: `age_ms`. It checks a region's age against whatever the aggregation interval is right now, so it doesn't care if the interval changes.

So the patch does two things:

1. Sets `min_age_region` to 0.
2. Adds an `age_ms` filter that skips regions younger than `min_age`.

If you don't use auto-tuning, nothing changes. If you do, 2 minutes means 2 minutes again. It's 21 lines in `mm/damon/reclaim.c`.

SJ reviewed it, made a few small edits and applied it to damon/next. It should go to mm.git in about a week. [Patch and review on lore](https://lore.kernel.org/20261130-damon-reclaim-age-ms-v1-1-595659163211@crusoe.ai).

## Testing the patch

A 16 vCPU, 62 GiB VM. A big cold anonymous buffer plus 1 GiB of hot memory. DAMON_RECLAIM with auto-tuning on, `min_age` 120 s, watermarks forced active, 10 minutes.

| Kernel | Cold buffer | What happened |
|---|---|---|
| Unpatched | 8 GiB | Not a single region tried. Nothing paged out. |
| Unpatched | 48 GiB | Same. |
| Patched | 48 GiB | Nothing until 181 s, then steady pageout. About 1 GiB by 600 s. |

The patched run only stopped at about 1 GiB because of the time quota.

## What about vLLM?

We also tried the same idea on the workload that started all this: vLLM CPU inference with a 3B model and 32 concurrent users. We didn't use the patched module there. We set up a DAMON pageout scheme by hand through sysfs with `damo`, using the same `age_ms` filter, and compared it with no DAMON, with the broken setup, and with SJ's workaround (minimum age set straight to 2 aggregation intervals).

What we saw, over 4 runs each:

1. Broken setup: 0.06 GiB saved out of 18.4 GiB. Same bug as above.
2. age_ms filter: about 1.8 GiB saved per server, for 0.2% throughput and 0.3% inter-token latency. Almost nothing came back from swap.
3. Workaround: more memory saved, about 2.5 GiB, but it cost 0.7% throughput and read about 10× as much back from swap. 2 intervals is only about 15 seconds at the tuned interval, so it pages out memory vLLM still uses now and then.

## The PSI brake doesn't work with MGLRU

Every DAMON setup here had a memory PSI goal. The idea is simple. If DAMON pages out something the workload still needs, the workload stalls reading it back, PSI goes up, and DAMON slows itself down. It's the brake.

With MGLRU, the brake never touched. PSI read 0.00% in every run. Even the workaround, with about 8,000 major faults per run and 0.028 GiB read back from swap, showed 0. So DAMON's quota sat at its maximum about 77% of the time in all three DAMON setups.

A swap-in only counts as a memory stall if the page was marked as part of the working set when it was reclaimed. With MGLRU, the pages DAMON pages out don't carry that mark. So the stalls happen, but PSI doesn't count them.

And MGLRU isn't something we turned on. It's Debian's default, which is what our VMs ran.

To check if it was MGLRU, we switched to the classic LRU at runtime (`echo n > /sys/kernel/mm/lru_gen/enabled`) and reran the workaround and the filter, 4 runs each:

| | Workaround<br>MGLRU | Workaround<br>classic | age_ms<br>MGLRU | age_ms<br>classic |
|---|---|---|---|---|
| Throughput | −0.7% | −0.3% | −0.2% | −0.1% |
| RSS saved | 2.54 GiB | 1.70 GiB | 1.80 GiB | 1.55 GiB |
| Swap read back | 0.028 GiB | 0.003 GiB | 0.003 GiB | 0.002 GiB |
| PSI (some) | 0.00% | 0.002% | 0.00% | 0.002% |
| Quota at max | 78% | 24% | 78% | 51% |

With the classic LRU, PSI saw the swap-ins. Only 10 to 30 ms per run, but enough for the goal to hold DAMON back. The workaround's cost more than halved, and its swap-ins dropped about 10×, to the filter's level.

So the workaround is only safe if the PSI brake works, and with MGLRU it doesn't. The age_ms filter barely changed between the two. It doesn't need the brake, because it never touches anything younger than 2 minutes. That's the main reason I think it should be the default.

I'd check the swap-ins against PSI separately if you're using a DAMON PSI goal with MGLRU. We would have missed this if we'd only looked at how much memory we freed.

Once the patch lands, 2 minutes will mean 2 minutes again.
