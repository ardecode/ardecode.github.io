---
layout: default
permalink: /author/arijit-desai/
title: Arijit Desai
search_title: Performance engineering and research
schema_type: ProfilePage
description: I work on LLM inference, CPU and GPU performance and Linux memory management. My experiments, patches and technical writing are here.
---
<article class="post" markdown="1">
<div class="post-content" markdown="1">

# Arijit Desai

I work on performance. A lot of what I write here starts with a benchmark I can't explain.

I set DAMON to reclaim pages after two minutes. It waited two and a half hours. I traced that one to [how the kernel counted time]({% post_url 2026-12-03-damon-reclaim-min-age %}). In another test I changed the CPU frequency governor and [time to first token doubled]({% post_url 2026-10-05-aiperf-cpu-governor-ttft %}) on a GPU server.

I did my master's in Computer Science at Stony Brook and worked on AI infrastructure and inference performance at Nutanix. I've also written about my Linux memory work at Crusoe.

## Writing and code

- [The KV Cache Wall](/research/kv-cache-wall/). Four posts on how llama.cpp reads the KV cache on a Xeon.
- [CPU inference](/topics/cpu-inference/), [benchmarking](/topics/benchmarking/) and [Linux memory](/topics/linux-memory/).
- [My projects](/projects.html) and [all posts](/blog/).

[GitHub](https://github.com/ardecode) · [LinkedIn](https://linkedin.com/in/arijitdesai) · [X](https://twitter.com/ardecode) · [Contact](/#contact)

</div>
</article>
