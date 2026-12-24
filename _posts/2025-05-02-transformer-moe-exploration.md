---
layout: post
title: "From Self-Attention to Mixture of Experts, One Question at a Time"
date: 2025-05-02
categories: [transformers, MoE, deep-learning]
search_title: "How mixture of experts changes the transformer feed-forward layer"
description: "I worked through a 10-token example to see where attention ends, where the FFN starts and how DeepSeekMoE routes tokens."
image: "/assets/img/share/transformer-moe-exploration.png"
image_alt: "16 experts · Picking 2 out of 16, or 8 out of 64"
read_next: ["life-of-a-token", "long-prompts-break-ttft-slo"]
last_modified_at: "2026-12-24T12:55:00-08:00"
---

I was reading the DeepSeekMoE paper and got stuck on a much simpler question. If I give a transformer 10 tokens, does the feed-forward network see all 10 together?

All the numbers below assume a hidden size of 768.

## What does self-attention give you?

Self-attention decides which tokens should pay attention to which. Each token comes out as a 768-dim vector that now carries some context from the others. 10 tokens in, a 10 × 768 matrix out.

That matrix goes to the feed-forward network (FFN).

## Do all 10 tokens go into one FFN together?

I was confusing two things here. You can process the 10 tokens together without mixing information between them.

Take the first linear layer. I multiply the 10 × 768 input by a 768 × 3,072 weight matrix. That gives me 10 rows back. Change row 3 of the input and only row 3 of the result changes.

That's what the papers mean by applying the FFN independently to each token. All 10 rows use the same weights.

## What does the FFN actually do?

Expand, apply a nonlinearity, compress back:

`FFN(x) = max(0, xW₁ + b₁)W₂ + b₂`

768 → 3,072 → 768. The inner size is called `d_ff` and is usually 4× the hidden size. (That's ReLU, from the original Transformer paper. GPT models use GELU. Same idea.)

The FFN is also where most of the parameters are. Per layer it has about twice the weights of attention.

## Where does MoE come in?

MoE swaps that one FFN for a set of FFNs, called experts, plus a small router. For each token the router picks the top K experts (often 2) and only those run.

So you get a lot more parameters without a lot more compute per token. 16 experts with top-2 routing is 16× the FFN parameters, but each token only runs 2 of them.

## So what's the problem?

I'd have expected smaller experts to save compute. But the authors also increased the number of experts each token goes through.

## Fine-grained experts

In DeepSeekMoE the authors cut each expert into `m` smaller ones.

1. Each small expert's hidden size drops to `d_ff / m`.
2. You now have `m` times as many experts.
3. The router picks `mK` of them instead of `K`.

Total parameters stay the same. Compute per token stays the same. What changes is how many ways the experts can be combined.

16 experts with top-2 routing gives 120 possible combinations. Split each one into 4 and you have 64 experts with top-8 routing. That's 4,426,165,368 combinations. Same compute, from 120 to 4.4 billion.

Smaller experts can stick to narrower jobs, and the router has far more ways to mix them.

DeepSeekMoE also keeps a few "shared" experts that every token goes through, so the routed ones don't all have to relearn common knowledge.

## What I took away

I can batch all 10 tokens when I run the FFN. Each row still goes through it independently. With MoE those 10 rows can end up going to different experts.
