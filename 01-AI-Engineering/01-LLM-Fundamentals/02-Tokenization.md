# Lesson 02 — Tokenization

[English](02-Tokenization.md) | [简体中文](02-Tokenization.CN.md)

[Index](README.md) · [← 01](01-Language-Modeling.md) · [03 →](03-Embedding.md)

## Mechanism

A tokenizer defines the discrete sample space and is part of the model contract. Byte-level byte pair encoding (BPE) starts with 256 UTF-8 byte symbols and greedily merges frequent adjacent pairs. Encoding replays learned merge priorities. Byte coverage avoids unknown characters in valid UTF-8. Unicode normalization, pre-tokenization, special-token handling and chat templates can still change token IDs substantially. SentencePiece also supports a unigram model, which selects segmentations using piece likelihoods instead of BPE merge ranks.

## Math and worked example

For pairs a and b in a sequence corpus, sum the indicator of adjacent occurrences across each independent sequence. Choose the maximal count, assign a new ID, then replace non-overlapping instances left to right. In two copies of abab, (a,b) appears four times and (b,a) twice. After one merge, abab becomes [256, 256]. Overlapping pairs can have more counted occurrences than actual replacements, as in aaa. Decode by joining bytes before converting to text.

## Engineering practice

Compare tokens per UTF-8 byte for held-out English, Chinese and code under the same tokenizer. Report corpus composition and normalization. A larger vocabulary may shorten sequences while increasing embedding and output projection size. In tiktoken, inspect how regex splitting precedes byte-pair merging. The lab treats each input line as one merge region.

Trace `ByteBPE` in the shared implementation, then run the focused test. See the [experiment lesson](13-Implementation-Experiments.md) for setup.

[Shared implementation](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_bpe_merge_and_unicode
```

## Interview questions

1. Why can two visually similar prompts have different token counts? How would you diagnose a failure after replacing a tokenizer?

[Answer key](Interview-Answers.md#lesson-02)

## Primary references

- [Subword BPE paper](https://aclanthology.org/P16-1162/)
- [SentencePiece paper](https://aclanthology.org/D18-2012/)
- [tiktoken implementation](https://github.com/openai/tiktoken/blob/0.8.0/src/lib.rs)
