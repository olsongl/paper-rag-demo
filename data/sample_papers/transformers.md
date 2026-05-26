# Attention-Based Sequence Models: A Practitioner's Overview

## Abstract

The Transformer architecture replaced recurrence with self-attention, enabling parallel training over sequences and dramatically improving performance on language tasks. This excerpt summarizes the core components, the role of positional encodings, common scaling laws observed in practice, and the architectural tradeoffs between encoder-only, decoder-only, and encoder-decoder variants.

## 1. Self-Attention

Self-attention computes a weighted sum of value vectors where the weights are derived from the dot product between queries and keys. Given input matrices Q, K, V in R^{n x d}, scaled dot-product attention is defined as softmax(QK^T / sqrt(d_k)) V. The sqrt(d_k) divisor stabilizes gradients when d_k is large, because the variance of the dot product grows linearly with dimension.

Multi-head attention runs h parallel attention operations on linear projections of Q, K, V, then concatenates and projects the result. Empirically, eight to sixteen heads is a typical choice. Each head can specialize: some heads track syntactic dependencies, others track positional offsets, and still others appear to function as no-ops.

## 2. Positional Encodings

Because self-attention is permutation-equivariant, models need a way to inject ordering. The original Transformer used sinusoidal encodings of the form PE(pos, 2i) = sin(pos / 10000^{2i/d}). Modern systems prefer learned absolute positions, rotary position embeddings (RoPE), or attention-with-linear-biases (ALiBi). RoPE in particular has become standard for large language models because it generalizes well to sequence lengths longer than those seen at training time.

## 3. Architectural Variants

Three families dominate. Encoder-only models, such as BERT, are trained with masked language modeling and excel at classification and extractive tasks. Decoder-only models, such as the GPT family, are trained on next-token prediction and excel at open-ended generation. Encoder-decoder models such as T5 separate encoding and decoding, which is useful when input and output distributions differ substantially, as in translation.

For most modern frontier systems, decoder-only Transformers have won out, primarily because the next-token-prediction objective scales cleanly with model and dataset size, and because in-context learning emerges naturally from such training.

## 4. Scaling

Empirical scaling studies have repeatedly shown that loss decreases as a power law in parameter count, dataset size, and training compute, provided the three are scaled together. The Chinchilla analysis found that, for a fixed compute budget, the optimal allocation is approximately twenty tokens per parameter, which was a substantial revision relative to earlier practice. Beyond pretraining, fine-tuning and reinforcement learning from human feedback consistently improve task adherence without much cost in raw capability.

## 5. Limitations

The vanilla self-attention layer has O(n^2) memory and compute in sequence length n. This has motivated work on FlashAttention (an IO-aware exact reformulation), sparse attention patterns, linear attention approximations, and state-space hybrids. For practitioners, FlashAttention is usually the easiest win because it preserves exact semantics while reducing memory traffic.

A second limitation is brittle factual recall: language models often produce fluent but unsupported claims. This is the central motivation for retrieval-augmented generation, in which a retriever supplies grounded context at inference time.
