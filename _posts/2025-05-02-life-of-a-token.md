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
excerpt: "I followed the two tokens in Hello world through GPT-2 small to see how the model computes 50,257 scores for the next token."
---

I wanted to trace what happens when I type `Hello world` into GPT-2 and ask it to generate one more token. I start with two words and end up with 50,257 scores. To keep track of the dimensions along the way I'm using GPT-2 small, which has 12 layers, an embedding size of 768 and a context length of 1,024 tokens.

## 1. Text to tokens

GPT-2 uses Byte Pair Encoding to split the input into tokens. In this case I get `Hello` and ` world`, with the space included in the second token. Both words happen to fit in one token each. A less common word can take several.

## 2. Tokens to IDs

Looking up `Hello` and ` world` in GPT-2's vocabulary gives me 15496 and 995 respectively. I use these IDs as row numbers in the next step.

## 3. IDs to embeddings

The embedding matrix has 50,257 × 768 entries. When I look up row 15496 I get 768 numbers representing `Hello`, and row 995 gives me the vector for the second token. This matrix alone accounts for 38.6 million parameters, close to a third of GPT-2 small.

## 4. Add the position

If I moved a token to a different position I'd still look up the same row in the embedding matrix. GPT-2 learns a separate 1,024 × 768 matrix for positions, so I add the first position's vector to the first token embedding and the second position's vector to the second. These sums are the inputs to the first layer.

## 5. Inside a layer

I can follow the second token through each of the 12 layers by looking at two operations.

1. In attention, ` world` can use information from `Hello` as well as itself. The causal mask prevents the first token from looking ahead at the second.
2. The feed-forward network (FFN) processes each token independently using the same weights. For each vector the dimensions go from 768 → 3,072 → 768.

GPT-2 applies layer normalization before each operation and adds the result back to its input through a residual connection. This leaves me with one 768-dimensional vector per token at the end of the layer. Since the input and output dimensions match, I can stack 12 layers in GPT-2 small or 96 in the largest GPT-3 model.

## 6. Vectors to logits

After the final layer normalization, I multiply the output by the transpose of the embedding matrix from step 3. Reusing the matrix this way is called weight tying. I now have 50,257 scores, or logits, per position. To predict what follows the prompt I use the logits at the last position.

## 7. Logits to a token

If I always pick the token with the highest score I'm doing greedy decoding, which can get repetitive. I can also use softmax to convert the scores to probabilities and sample a token, adjusting the distribution with temperature, top-k or top-p.

## 8. Do it again

I append the selected token and repeat the process until I get an end-of-text token or reach the length limit. Each new token goes through all 12 layers, but because of the causal mask, appending it doesn't change the keys and values I computed for `Hello` and ` world`.

I can cache those keys and values at each layer and reuse them during generation. This is the KV cache. As the conversation gets longer, I have to read more of it for every additional token I generate.
