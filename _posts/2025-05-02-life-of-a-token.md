---
layout: post
title: "The Life of a Token in GPT"
date: 2025-05-02 12:00:00 -0000
categories: [GPT, Transformers, NLP]
search_title: "GPT-2 tokenization, attention and next-token prediction"
description: "I followed two tokens through GPT-2, from the token IDs for Hello world to 50,257 scores for the next token."
image: "/assets/img/share/life-of-a-token.png"
image_alt: "2 tokens · 50,257 scores for the next one"
read_next: ["transformer-moe-exploration", "kv-cache-wall-cpu"]
last_modified_at: "2026-12-24T12:55:00-08:00"
---

I type `Hello world` into GPT-2. For the next token I get 50,257 scores, one for every token in its vocabulary.

I wanted to follow those two words through the model. I'm using GPT-2 small here. It has 12 layers, 768 numbers per embedding and a context of 1,024 tokens.

## 1. Text to tokens

The model never sees characters. A tokenizer (Byte Pair Encoding, for GPT-2) chops the text into subword pieces. "Hello world" becomes two tokens: `Hello` and ` world`. The space belongs to the second token.

Common words get one token. Rare words get split into pieces.

## 2. Tokens to IDs

Each token is looked up in the vocabulary and swapped for an integer. `Hello` is 15496, ` world` is 995. That's all a token ID is. A row number.

## 3. IDs to embeddings

That row number indexes into an embedding matrix of 50,257 × 768. Row 15496 is the 768-number vector for `Hello`.

Think about this. That one matrix is 38.6 million parameters, close to a third of GPT-2 small.

## 4. Add the position

Attention by itself doesn't know word order. "Dog bites man" and "man bites dog" have the same tokens. So GPT-2 learns a second vector for every position (a 1,024 × 768 matrix) and adds it to the token embedding. That sum is what goes into the first layer.

## 5. Inside a layer

Each of the 12 layers does two things.

1. Attention: Every token looks at the tokens before it (never after, that's the causal mask) and pulls in what's relevant. This is where ` world` picks up that it came after `Hello`. There are 12 heads running in parallel, each free to look for something different.
2. Feed-forward network (FFN): Each token's vector goes through the same small MLP, on its own. 768 → 3,072 → 768. Attention moves information between tokens. The FFN works on what each token has collected.

Both are wrapped with a residual connection (add the input back to the output) and layer normalization. GPT-2 puts the layer norm before each block instead of after, which makes deep stacks easier to train.

A layer gives back the same shape it took in, one 768-dim vector per token. That's why you can stack 12 of them. Or 96, like GPT-3.

## 6. Vectors to logits

After the last layer and one final layer norm, each vector is multiplied by the transpose of the embedding matrix from step 3. GPT-2 reuses that matrix instead of learning a new one (weight tying). Out come 50,257 numbers, one score per vocabulary entry. These are the logits.

For generation, only the logits at the last position matter. That's the model's guess for what comes next.

## 7. Logits to a token

Softmax turns the logits into probabilities. Then you pick one.

Always picking the highest (greedy decoding) is the simplest option, but it gets repetitive. Usually the next token is sampled instead, with temperature, top-k or top-p deciding which tokens are likely to get picked.

## 8. Do it again

Append the new token and run the whole thing again. Stop at an end-of-text token or a length limit.

Each new token goes through all 12 layers. The keys and values for `Hello` and ` world` haven't changed, so I can keep those and use them again. That's the KV cache.

The longer the conversation, the more of that cache I have to read to generate just one more token.
