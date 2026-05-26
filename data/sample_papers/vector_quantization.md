# Vector Quantization for Efficient Nearest-Neighbor Search

## Abstract

Vector quantization (VQ) compresses high-dimensional embeddings into compact codes that approximate the original geometry. In nearest-neighbor search, VQ trades a small amount of recall for very large reductions in memory and compute. This excerpt covers product quantization, residual quantization, and the inverted-file (IVF) index, and discusses when each is appropriate.

## 1. Why Quantize

A modern embedding model produces vectors with hundreds to thousands of dimensions, each typically stored as 32-bit floats. A corpus of one billion vectors at 768 dimensions therefore requires about 3 TB of memory. Quantization reduces this to tens of bytes per vector, which is often the difference between fitting in RAM and requiring an out-of-memory index.

## 2. Product Quantization

Product quantization (PQ) splits each vector into m subvectors and quantizes each subvector independently using a small codebook, typically with 256 entries per subvector so that each code fits in one byte. A 768-dimensional vector with m = 96 becomes a 96-byte code, a 32x reduction relative to half-precision floats.

Distance between a query and a quantized vector is computed using asymmetric distance computation: the query is kept in full precision, and the distance to each centroid is precomputed in a small lookup table. Summing the m table lookups yields an approximate squared L2 distance that is unbiased and surprisingly accurate.

## 3. Residual Quantization

Residual quantization (RQ) applies multiple quantizers in sequence, each encoding the residual error left by the previous stage. With L stages of K codewords each, RQ produces L * log2(K) bits per vector and represents up to K^L distinct points. RQ tends to achieve higher recall than PQ at the same bit budget but is more expensive to train and to search.

## 4. Inverted-File Index

The inverted-file index (IVF) partitions the corpus by k-means clustering, then stores vectors in the posting list of their nearest centroid. At query time, the query is compared only against the n_probe nearest centroids' posting lists. Higher n_probe trades latency for recall; values between 8 and 64 are common.

IVF is typically combined with PQ (IVF-PQ) so that vectors inside posting lists are stored as PQ codes. This is the workhorse index of FAISS for billion-scale corpora.

## 5. HNSW vs IVF

Hierarchical Navigable Small World graphs (HNSW) often beat IVF on recall at low query latency, especially in moderately sized indexes. HNSW costs roughly 50 to 200 bytes per vector for the graph itself, on top of the vector data, so it can be more memory hungry than IVF-PQ.

A reasonable rule of thumb: under 10 million vectors with abundant RAM, HNSW with full-precision vectors; over 100 million vectors or memory-constrained, IVF-PQ. Between those ranges, benchmark both for your workload.

## 6. Evaluation

Recall@k is the dominant metric. For retrieval pipelines that feed an LLM, recall@10 of approximately 0.95 against a brute-force baseline is usually sufficient because a reranker can correct local ordering. When recall must be exact, brute-force search on a GPU is competitive up to roughly one million vectors and is far simpler than maintaining a quantized index.
