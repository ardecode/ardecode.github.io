---
layout: post
title: "TTFT Doubled. The GPU Didn't Notice."
date: 2026-10-05
categories: [LLM, Inference, Benchmarking]
search_title: "How the CPU governor doubled AIPerf TTFT on vLLM"
description: "I changed the CPU governor. AIPerf measured 84 ms and then 167 ms to first token. The time vLLM spent on prefill barely moved."
image: "/assets/img/share/aiperf-cpu-governor-ttft.png"
image_alt: "84 → 167 ms · Time to first token in AIPerf"
read_next: ["long-prompts-break-ttft-slo", "kv-cache-wall-cpu-part-3"]
last_modified_at: "2026-12-24T12:55:00-08:00"
excerpt: "I changed the CPU governor from performance to powersave and measured an increase in time to first token from 84 ms to 167 ms while vLLM spent less time prefilling."
---

I was benchmarking a vLLM endpoint with [AIPerf](https://github.com/ai-dynamo/aiperf) when I changed the CPU frequency governor from `performance` to `powersave`. Time to first token (TTFT) went from 84 ms to 167 ms with the same model and command. Decode speed stayed the same, and vLLM reported spending slightly less time on prefill.

I had the AIPerf client and vLLM running on the same host, so changing the governor affected both. To understand where the additional time went I compared the timestamps AIPerf uses for TTFT and its `effective_*` and `active_*` metrics with the times reported by the engine.

## Setup

- Host: dual-socket Intel Xeon Gold 6448Y, 64 cores / 128 threads. Governor changed on all 128.
- GPU: one NVIDIA L40S running vLLM. OpenAI chat endpoint, streaming, `max_model_len` 4096.
- Client: AIPerf with 32 workers (`--concurrency 32`), not pinned to CPUs. Same container as vLLM, hitting `127.0.0.1`.
- The only change: `cpupower frequency-set -g performance` vs `-g powersave`. The box normally runs `schedutil`.

I measured the CPU frequencies under both governors during the benchmark.

| Governor | Average | Range |
|---|---|---|
| performance | 3.7–4.0 GHz | max 4.1 GHz |
| powersave | ~800 MHz | min ~756 MHz |

On `powersave` the CPUs ran at about a fifth of the frequency I measured on `performance`. I used the following command for both runs.

```bash
aiperf profile \
  --model <model_name> \
  --tokenizer <model_tokenizer> \
  --endpoint-type chat \
  --url http://127.0.0.1:8000 \
  --streaming \
  --concurrency 32 \
  --request-count 128 \
  --warmup-request-count 32 \
  --synthetic-input-tokens-mean 256 \
  --synthetic-input-tokens-stddev 0 \
  --output-tokens-mean 128 \
  --output-tokens-stddev 0 \
  --extra-inputs ignore_eos:true \
  --random-seed 42 \
  --ui none
```

After 32 warmup requests I measured 128 requests with 256 input tokens each. Setting `ignore_eos` forced every request to generate exactly 128 output tokens.

## What AIPerf saw

| Client metric | performance | powersave | Change |
|---|---|---|---|
| TTFT avg (p50) | 83.87 ms (78.6) | 166.50 ms (153.2) | +99% |
| `http_req_waiting` (TTFB) | 83.63 ms | 165.80 ms | +98% |
| `http_req_sending` | 0.17 ms | 0.49 ms | 3.0× |
| `http_req_blocked` | 0 | 0 | |
| `credit_to_start_latency` | 0.80 ms | 2.05 ms | 2.6× |
| Request latency | 936.9 ms | 1015.7 ms | +8.4% |
| ITL | 6.84 ms | 6.80 ms | flat |
| Decode duration | 853.0 ms | 849.2 ms | flat |
| Output tokens/s | 4273 | 3927 | −8.1% |
| Requests/s | 33.96 | 31.17 | −8.2% |
| Benchmark duration | 3.77 s | 4.10 s | +8.8% |
| `effective_concurrency` avg (max) | 31.82 (32) | 31.66 (32) | |
| `effective_prefill_concurrency` avg | 2.85 | 5.19 | up |
| `effective_decode_concurrency` avg | 28.97 | 26.47 | |

TTFT tracked `http_req_waiting` (time to first byte) almost 1:1. It increased by about 83 ms while total request latency increased by about 79 ms. That accounts for the ~8% drop in throughput almost entirely before the first token arrived, consistent with the flat inter-token latency (ITL) and decode rate.

## What vLLM saw

| Server metric (vLLM `/metrics`) | performance | powersave | Change |
|---|---|---|---|
| `request_prefill_time` avg | 50.4 ms | 42.6 ms | −15% |
| `request_queue_time` avg | 7.82 ms | 0.07 ms | down |
| `request_decode_time` avg | 853.4 ms | 842.3 ms | flat |
| `num_requests_running` p50 / max | 32 / 32 | 32 / 32 | |
| `num_requests_waiting` max | 1 | 0 | |

On `powersave`, prefill time decreased and queue time dropped to almost zero. I still had 32 requests running with `num_requests_waiting` at 0. My interpretation is that the slower client spread out the requests enough for fewer of them to land in the same prefill batch.

## Where did the time go?

I subtracted vLLM's prefill and queue times from the TTFT I measured at the client.

- performance: 83.87 − 50.4 − 7.82 ≈ **26 ms**
- powersave: 166.50 − 42.6 − 0.07 ≈ **124 ms**

The time left over increased about 4.8× as CPU frequency dropped by a factor of about 5×. That interval includes AIPerf preparing and sending the request, HTTP, vLLM's API server and tokenization. Since both processes shared the host I can't assign the increase to the client alone.

## The prefill concurrency trap

I also saw `effective_prefill_concurrency` increase from 2.85 to 5.19 even though vLLM spent less time on prefill. AIPerf counts the entire interval from request start to first token on the client's clock as prefill. When TTFT doubled, those intervals overlapped for longer, increasing the reported concurrency.

The AIPerf maintainers confirmed this in [issue #1424](https://github.com/ai-dynamo/aiperf/issues/1424): `effective_*` and `active_*` are all client-based. Only the `server_metrics` exports use server timestamps. They also pointed out that if the client doesn't have enough CPU, it can fall behind the target concurrency or request rate and inflate the client metrics.

## Did the client still hit 32?

I checked when each request actually started since AIPerf issues credits one at a time even during a concurrency burst. Each request yields to the event loop and opens a new `aiohttp.ClientSession`, giving the CPU frequency a chance to affect how quickly I get to 32.

| First 32 profiling requests | performance | powersave |
|---|---|---|
| Time to issue / start all 32 | 1.16 / 1.19 ms | 4.12 / 4.10 ms |
| HTTP requests started in the first 1 ms | 26 / 32 | 8 / 32 |
| Unique workers | 32 | 32 |
| Time spent at 32 in flight | 98.2% | 97.2% |

Both runs spent 97–98% of the time with 32 requests in flight. The difference was in the first millisecond, when 26 of 32 requests started on `performance` compared to only 8 on `powersave`.

## What I do now

I use `performance` on the AIPerf host when comparing engines or GPUs. I haven't measured `schedutil` yet. If TTFT changes, I check ITL and the prefill and queue times in `server_metrics` alongside the client timings. In this run, looking at TTFT and `effective_prefill_concurrency` alone would have led me to investigate GPU prefill even though the additional time was spent elsewhere.
