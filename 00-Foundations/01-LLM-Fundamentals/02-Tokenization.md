# Lesson 02 — Tokenization

[English](02-Tokenization.md) | [简体中文](02-Tokenization.CN.md)

[Index](README.md) · [← 01](01-Language-Modeling.md) · [03 →](03-Embedding.md)

## Overview

Lesson 01 treated tokenization as whitespace splitting. Here we build a tokenizer that can encode multilingual text and discover common multi-byte pieces from data. You need Python lists, dictionaries, and the distinction between text and the bytes that represent it. UTF-8 encodes each Unicode code point as one to four bytes. For example, `a` is byte 97, while `中` is three bytes, hex `E4 B8 AD`.

## Motivation

If a model is trained with one tokenizer and served with another, the same input ID can look up an unrelated embedding row. Even identical vocabulary sizes cannot reveal the mismatch. Tokenization also affects context limits and cost: a long text can fit under one tokenizer and exceed a token budget under another.

## Learning objectives

- Trace a round trip from Unicode text to bytes, token IDs, and decoded text.
- Learn two BPE merges by hand and replay them on new input.
- Diagnose mismatches in tokenizer configuration and explain the vocabulary–sequence length tradeoff.

## Lesson outline

1. **Mechanism** defines the byte vocabulary and distinguishes fitting merges from using them.
2. **Math and worked example** shows how pair counts and rewrite order produce a concrete vocabulary.
3. **Engineering practice and integrated example** rerun the trace in Python and connect its behavior to production tokenization.

## Detailed lesson: from text to model inputs

### 1. Text is not a tensor

A model cannot multiply the string "coffee" by a weight matrix. First we need a reproducible way of representing text as a finite sequence of symbols. A Unicode code point identifies a character; UTF-8 encodes code points as bytes. A *token*, however, is a unit defined by a particular tokenizer, not necessarily a character, byte, or word. For example, the text `中a` has two code points and four UTF-8 bytes: [228,184,173,97]. A byte-level tokenizer can represent this even if the Chinese character never occurred in its training corpus. A token ID is an index, not a numerical measurement of its meaning.

### 2. Why not just split on spaces?

Consider a vocabulary trained on "play", "played", "playing". A word-level tokenizer needs three separate entries, and "playful" may be unknown. A character-level tokenizer handles new words but requires seven tokens for "playing". A subword system might represent it as ["play","ing"], sharing pieces across words. Neither splitting is intrinsically correct; the objective is a usable trade-off between vocabulary size, sequence length, coverage and training quality. Word segmentation is especially difficult for languages without whitespace boundaries.

| Strategy | Example for playing | Main trade-off |
| --- | --- | --- |
| Word-level | [playing] | Short sequences but large vocabulary and unknown words |
| Character-level | [p,l,a,y,i,n,g] | Small vocabulary but long sequences |
| Subword | [play,ing] | Shares reusable pieces; segmentation depends on learned vocabulary |
| Byte-level | UTF-8 bytes, optionally merged | Broad coverage; rare text may use many tokens |

### 3. Learn BPE by hand

Use the toy corpus ["low","low","lower","new"]. Begin with characters rather than bytes for this illustration. The first counts are (l,o):3, (o,w):3, (w,e):1, (e,r):1, (n,e):1, (e,w):1. Resolve ties by choosing (l,o). Replace it everywhere: ["lo w","lo w","lo w e r","n e w"]. Now (lo,w):3 is the largest count; merge into "low". The corpus becomes ["low","low","low e r","n e w"]. With only these two learned rules, "lowest" encodes as ["low","e","s","t"] if the base vocabulary contains s and t; byte-level BPE always has their bytes available. Crucially, encoding a new input does not count pairs afresh: it reuses the training-time merge order.

The production byte version uses 256 base symbols rather than the illustrative alphabet. Each new merge maps a pair of IDs to an additional ID. A vocabulary with 256 base bytes and 100 successful merges has 356 entries before special tokens. A tokenizer artifact must include not merely the vocabulary but the merge priorities and preprocessing configuration.

### 4. BPE, WordPiece, Unigram and SentencePiece are different

BPE greedily learns frequent adjacent merges. WordPiece commonly uses a vocabulary of subwords and longest-match-first segmentation at inference (often with continuation markers such as ##); its training criterion is not simply raw BPE pair count. Exact WordPiece training recipes vary. For example, given ["play","##ing","##er"] and the appropriate vocabulary, "playing" becomes ["play","##ing"]. If no complete segmentation exists, an unknown token may be emitted.

A unigram tokenizer begins with candidate pieces, assigns probabilities to them, and chooses a segmentation with maximum product of piece probabilities (or minimum summed negative log probability). Suppose possible segmentations of "abc" are [ab,c] and [a,bc], with probabilities $`0.3\times0.2=0.06`$ and $`0.1\times0.4=0.04`$. The former wins under this toy model. Training prunes pieces while preserving likelihood. SentencePiece is a tokenizer toolkit that supports BPE and unigram, can operate on raw sentences, and represents whitespace explicitly; it is not a third synonym for BPE.

### 5. Special tokens, templates and deployment

BOS marks sequence start; EOS can mark a stopping boundary; padding enables rectangular batches; chat role delimiters identify message roles. These are model-specific, not universal. Chat templates serialize roles and messages into the actual token stream, so the same visible prompt can have different IDs under different templates. Do not manually insert another BOS if the template already includes it. Stop strings and EOS IDs are related but distinct stopping controls.

Example: a service reserves 512 output tokens from an 8192-token context limit. A serialized prompt of 7600 tokens fits the remaining 7680 tokens; a 7800-token prompt does not. Count the actual system message, chat template, tools and retrieved documents, not just the visible user words. Truncating by character count can break both context budgets and semantics. For reliable deployment, pin tokenizer revision with the checkpoint, test known encoded IDs, and round-trip representative text. Normalization can change the original string, and individual byte tokens may not decode independently.

### 6. Practice before moving on

Implement a single pair-counting pass using Counter and compare it with ByteBPE. Explain why overlapping adjacent pairs must not be replaced twice. Test an unseen Unicode string, whitespace, an empty input, and a string containing emoji. Compare token counts for equal-length English, Chinese and code samples using the *same* tokenizer; do not generalize from one sentence. Report bytes, characters, token count and configuration. Distinguish a tokenizer trained on this tiny corpus from a production tokenizer trained on diverse data.


## Mechanism

A tokenizer defines the discrete sample space and is part of the model contract. Byte-level byte pair encoding (BPE) starts with 256 UTF-8 byte symbols and greedily merges frequent adjacent pairs. Encoding replays learned merge priorities. Byte coverage avoids unknown characters in valid UTF-8. Unicode normalization, pre-tokenization, special-token handling and chat templates can still change token IDs substantially. SentencePiece also supports a unigram model, which selects segmentations using piece likelihoods instead of BPE merge ranks.

## Math and worked example

Let the corpus contain $`N`$ independent sequences, with length $`T_n`$ for sequence $`n`$. The frequency of adjacent pair $`(a,b)`$ is:

```math
C(a,b)=\sum_{n=1}^{N}\sum_{i=1}^{T_n-1}\mathbf{1}\!\left[s_i^{(n)}=a,\ s_{i+1}^{(n)}=b\right]
```

The indicator is 1 when the condition holds and 0 otherwise. Each iteration selects a highest-count pair, breaking ties deterministically:

```math
(a^*,b^*)\in\operatorname*{arg\,max}_{(a,b):\,C(a,b)>0} C(a,b)
```

Stop when no adjacent pair remains. After $`M`$ successful merges, the byte-level BPE vocabulary size (excluding special tokens) is:

```math
|\mathcal V|=256+M,\qquad M=100\implies|\mathcal V|=356
```

The initial counts for two copies of abab are:

```math
\begin{aligned}C(a,b)&=2+2=4,\\ C(b,a)&=1+1=2.\end{aligned}
```

A unigram model assigns probability $`p(u)`$ to each piece $`u`$. Let $`\mathcal S(x)`$ be the valid segmentations of text $`x`$. The highest-product segmentation also minimizes the sum of negative log probabilities:

```math
\begin{aligned}s^*&=\operatorname*{arg\,max}_{s=(u_1,\ldots,u_k)\in\mathcal S(x)}\prod_{i=1}^{k}p(u_i)\\&=\operatorname*{arg\,min}_{s=(u_1,\ldots,u_k)\in\mathcal S(x)}-\sum_{i=1}^{k}\ln p(u_i).\end{aligned}
```



```math
\begin{aligned}P([ab,c])&=0.3\times0.2=0.06,\\P([a,bc])&=0.1\times0.4=0.04.\end{aligned}
```

The first segmentation wins. For a context budget, let $`C`$ be total capacity, $`R`$ reserved output length, and $`T`$ the serialized input token count:

```math
T+R\le C,\qquad T\le8192-512=7680
```



For pairs a and b in a sequence corpus, sum the indicator of adjacent occurrences across each independent sequence. Choose the maximal count, assign a new ID, then replace non-overlapping instances left to right. In two copies of abab, (a,b) appears four times and (b,a) twice. After one merge, abab becomes [256, 256]. Overlapping pairs can have more counted occurrences than actual replacements, as in aaa. Decode by joining bytes before converting to text.

Starting with byte IDs `a=97` and `b=98`, training on two copies of `abab` selects `(97,98)` as merge 256, as shown above. Each training sequence is now `[256,256]`. Recounting gives `(256,256)` twice, so merge 257 represents the bytes `abab`. In the lab, equal-frequency pairs are ordered by their integer ID tuples. During encoding we replay the two merges in order, with the rules fixed. For unseen input `ababab`:

| Step | Representation |
| --- | --- |
| UTF-8 byte IDs | `[97,98,97,98,97,98]` |
| Apply merge 256 | `[256,256,256]` |
| Apply merge 257 left to right | `[257,256]` |
| Concatenate the bytes for IDs 257 and 256 | `b'ababab'` |
| Decode the complete byte string | `ababab` |

The last step works even when individual token pieces end partway through a multi-byte character. Decode the complete byte stream as UTF-8. The model’s token IDs refer to vocabulary entries, which may contain multiple bytes.

## Engineering practice

Compare tokens per UTF-8 byte for held-out English, Chinese and code under the same tokenizer. Report corpus composition and normalization. A larger vocabulary may shorten sequences while increasing embedding and output projection size. In tiktoken, inspect how regex splitting precedes byte-pair merging. The lab treats each input line as one merge region.

Trace `ByteBPE` in the shared implementation, then run the focused test. See the [experiment lesson](13-Implementation-Experiments.md) for setup.

[Shared implementation](fundamentals.py) · [Tests](test_fundamentals.py) · [Experiments](experiments.py)

```bash
python -m unittest -v test_fundamentals.FundamentalsTests.test_bpe_merge_and_unicode
```

## Integrated example

Run from the chapter directory after installing the [lab dependencies](13-Implementation-Experiments.md#run-the-lab).

```python
from fundamentals import ByteBPE

tokenizer = ByteBPE(["abab", "abab"], num_merges=2)
assert tokenizer.encode("ababab") == [257, 256]
assert tokenizer.encode("中") == [228, 184, 173]
assert tokenizer.decode(tokenizer.encode("中ababab")) == "中ababab"
print(tokenizer.encode("中ababab"))  # [228, 184, 173, 257, 256]
```

The merge corpus contains only ASCII, yet the base byte vocabulary covers `中`. The mixed string consumes five tokens, two of them learned composites. Repeat with one merge and compare sequence length and vocabulary size. To investigate a production mismatch, compare UTF-8 bytes, pre-tokenization, vocabulary plus merge configuration, chat template, and special-token settings for the same text and record the first divergent step. The lab omits these production preprocessing choices and scans the string once per merge for clarity.

## Final summary

Byte coverage supplies a fallback for unseen text. Training discovers frequent pairs and encoding replays the learned rules. The resulting vocabulary and preprocessing are part of the model interface. Lesson 03 uses the resulting IDs as embedding row indices.

## Knowledge checks

1. With the same training corpus and one merge, what IDs represent `ababab`? **Check:** `[256,256,256]`.
2. Why does `aaa` contain two adjacent `aa` pairs but allow only one replacement in a pass? **Check:** both pairs share the middle byte and applying one consumes it.

## Interview questions

1. Why can two visually similar prompts have different token counts? How would you diagnose a failure after replacing a tokenizer?

[Answer key](Interview-Answers.md#lesson-02)

## Primary references

- [Subword BPE paper](https://aclanthology.org/P16-1162/)
- [SentencePiece paper](https://aclanthology.org/D18-2012/)
- [tiktoken implementation](https://github.com/openai/tiktoken/blob/0.8.0/src/lib.rs)
