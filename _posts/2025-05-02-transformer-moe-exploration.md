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
excerpt: "I worked through how a transformer processes 10 tokens independently in one matrix multiplication and how DeepSeekMoE changes which experts each token uses."
---

While reading the DeepSeekMoE paper I realized I wasn't clear on what it meant to apply the feed-forward network independently to each token. If I give the transformer 10 tokens and run one matrix multiplication on all 10, where does the independence come from? I used a hidden size of 768 to work through the dimensions.

## What does self-attention give you?

After self-attention I have a 10 × 768 matrix with one row per token. Each row can already contain information from other tokens by the time I pass it to the feed-forward network (FFN).

## Do all 10 tokens go into one FFN together?

I multiply the 10 × 768 input by a 768 × 3,072 weight matrix. This gives me 10 rows back. If I change row 3 of the input to this multiplication, only row 3 of the result changes. That's how I can batch all 10 tokens together and still apply the same FFN independently to each one.

## What does the FFN actually do?

For a single row `x`, the original Transformer paper uses two linear transformations with a ReLU in between.

`FFN(x) = max(0, xW₁ + b₁)W₂ + b₂`

Following the dimensions through the two multiplications gives me 768 → 3,072 → 768. In this example the intermediate size, `d_ff`, is 4× the hidden size. The two weight matrices together account for about twice as many weights per layer as attention. GPT-2 uses GELU in place of ReLU.

## Where does MoE come in?

With a mixture of experts (MoE) I have several FFNs and a router that picks the top K experts for each token. If I use 16 equally sized experts with top-2 routing, I have 16× the FFN parameters available, but I only evaluate 2 experts per token.

## So what's the problem?

What puzzled me about DeepSeekMoE was that the authors made each expert smaller and then increased the number of experts used per token by the same factor. I wanted to see what that bought them at the same compute budget.

## Fine-grained experts

In their fine-grained configuration, the authors split each expert into `m` smaller experts.

1. Each small expert's hidden size drops to `d_ff / m`.
2. You now have `m` times as many experts.
3. The router picks `mK` of them instead of `K`.

The increase in active experts cancels out the reduction in width, keeping the total expert parameters and FFN compute per token the same. The difference shows up when I count how many combinations the router can choose from.

With 16 experts and top-2 routing I get 120 possible pairs. If I split each expert into 4, I have 64 experts with top-8 routing and 4,426,165,368 possible combinations, or about 4.4 billion. This gives the smaller experts room to specialize and lets the router combine those specializations differently for each token.

DeepSeekMoE also assigns some experts to every token so the routed experts don't each have to learn the same common information.

## What I took away

Going back to my 10 tokens, I can batch them because each output row depends only on the corresponding input row at the FFN. With MoE I can still batch the rows assigned to a given expert, but the router can send each of the 10 tokens to a different combination of experts.
