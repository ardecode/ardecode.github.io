---
layout: default
title: The KV Cache Wall
search_title: KV cache benchmarks for CPU inference in llama.cpp and vLLM
description: I measured CPU attention, full decode and retrieval on Qwen2.5. Results for thread scheduling, KV precision and sparse attention on a 48-core Xeon.
permalink: /research/kv-cache-wall/
image: /assets/img/share/kv-cache-wall-cpu-part-4.png
image_alt: Selective attention took aggregate decode from 72 to 193 tokens per second at 16 x 32K.
research: true
schema_type: CollectionPage
---
<article class="post" markdown="1">
<header class="post-header">
  <a class="back-link" href="/topics/cpu-inference/">← CPU inference</a>
  <h1 class="post-title">The KV Cache Wall</h1>
  <div class="post-meta"><a href="/author/arijit-desai/">Arijit Desai</a> · December 24, 2026</div>
</header>
<div class="post-content" markdown="1">

My first test was one sequence at 16K on a 32-core Xeon. I changed the KV cache in llama.cpp from f16 to q8_0. Decode dropped from 16.4 to 8.2 tokens/s.

I ended up changing how the threads divided the work, how often they converted each row and eventually which rows they read.

## The four experiments

{% assign parts = site.posts | where_exp: "item", "item.kv_part != nil" | sort: "kv_part" %}
{% for item in parts %}
<a class="topic-entry" href="{{ item.url }}"><strong>{{ item.kv_part }}. {{ item.kv_label }}</strong><span class="detail">{{ item.description }}</span></a>
{% endfor %}

## Where the time went

For the runs below I used a bare-metal Xeon Platinum 8488C, 48 physical cores on one NUMA node. Qwen2.5-7B-Instruct, Q8_0 weights, f16 KV cache, 16 sequences at 32K each. One cache stream per sequence. The default unified cache in llama-server takes a different path.

| llama.cpp | Time per decode step |
|---|---:|
| Original | 1,432.13 ms |
| Split the history across threads | 696.02 ms |
| Also share conversions across 7 query heads | 261.34 ms |

[How I measured the whole step]({% post_url 2026-12-20-kv-cache-wall-cpu-part-2 %}#how-much-faster-is-decode)

I reran the last version alongside one that kept the converted data in registers. In that comparison the original buffers took 268.24 ms and the register version took 222.37 ms. That's 72 tokens/s across the batch.

![Time spent in attention and the rest of a decode step, with and without selection.](/assets/img/kv-cache-wall/decode-step.svg)

Keeping 64 of 1,024 blocks for attention brought the step down to 82.78 ms, or 193 tokens/s. That includes picking the blocks and updating the index. [Including the initial index build]({% post_url 2026-12-24-kv-cache-wall-cpu-part-4 %}#the-first-decode-step), 33 steps took 2.91 seconds instead of 7.34. Both runs started after prefill.

## Two things I'd check before using these numbers

1. **Where did I put the timer?** In a separate single-sequence test I compared f16 and q8_0. In [all 20 pairs]({% post_url 2026-12-24-kv-cache-wall-cpu-part-3 %}#two-machines-two-context-lengths) the format that won in isolation lost inside the model.
2. **Which answers changed?** For timing I fed the model the same continuation tokens. For [retrieval]({% post_url 2026-12-24-kv-cache-wall-cpu-part-4 %}#which-44) I let it generate the answers. In Transformers, 7B got 44 out of 50 both ways, but lost one answer and picked up a different one. On the same questions 3B went from 28 to 21.

## Code and citation

I started with [llama.cpp at 9a576d607](https://github.com/ggml-org/llama.cpp/tree/9a576d6078994d9aa1af51e33daaa3bba677a5b2). The two proposed changes below cover scheduling and shared conversion. The block selector was a separate experiment.

{% include kv-links.html %}

[Download the timing table (CSV)](/research/kv-cache-wall/timings.csv) · [Cite this page (BibTeX)](/research/kv-cache-wall/citation.bib)

{% if site.kv_doi %}[Research paper DOI](https://doi.org/{{ site.kv_doi }}){% endif %}

</div>
</article>
