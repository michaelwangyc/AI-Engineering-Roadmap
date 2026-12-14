# Week 04 — Tokenization, generation and speculative decoding

分词、生成与推测解码 · 09/14–09/18, 2026

[Course index](../README.md) · [Official slides and readings](https://llmsystem.github.io/llmsystem2026fall/docs/Syllabus/)

> Independent study notes organized by the official syllabus, not CMU lecture transcripts or official slides. The source material remains authoritative.

### 9/14 — Tokenization and embedding
Subword tokenization trades vocabulary size against sequence length. BPE repeatedly merges frequent adjacent symbols; SentencePiece supports tokenization directly from text. Vocabulary lookup maps IDs to embedding rows. Increasing token count increases attention, cache and serving workload.

### 9/16 — Generation and speculative decoding
Autoregressive decoding samples one next token from a distribution derived from logits. Temperature, top-k and top-p change the sampling distribution. A draft model proposes several tokens; a target model verifies them in one forward pass. Exact speculative sampling uses acceptance probabilities based on target versus draft probabilities and a correction distribution when a proposal is rejected. Speed depends on proposal acceptance, draft cost and verification cost.

### 9/18 — Recitation 4
Compare tokenizers on identical text, then record token counts. For decoding, compare greedy and sampled sequences under fixed seeds, and measure how many speculative proposals are accepted.

**Study check:** explain why merely accepting every draft proposal changes the target distribution; derive the acceptance probability min(1,p(x)/q(x)) for a proposed token.

## Assigned reading
- BPE
- SentencePiece
- VOLT
- Speculative Decoding

## Official milestone
Project team due 9/16

