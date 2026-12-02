"""Small CPU references for the LLM Fundamentals labs."""
from collections import Counter
from itertools import pairwise
import math
import string

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def merge_pair(ids, pair, merged_id):
    result = []
    index = 0
    while index < len(ids):
        if tuple(ids[index:index + 2]) == pair:
            result.append(merged_id)
            index += 2
        else:
            result.append(ids[index])
            index += 1
    return result


class ByteBPE:
    """Byte-level BPE over independent strings, with deterministic tie breaking."""

    def __init__(self, corpus, num_merges):
        sequences = [list(line.encode("utf-8")) for line in corpus]
        self.merges = []
        self.vocab = [bytes([value]) for value in range(256)]
        for _ in range(num_merges):
            counts = Counter(pair for ids in sequences for pair in pairwise(ids))
            if not counts:
                break
            pair = min(counts, key=lambda key: (-counts[key], key))
            merged_id = len(self.vocab)
            self.merges.append((pair, merged_id))
            self.vocab.append(self.vocab[pair[0]] + self.vocab[pair[1]])
            sequences = [merge_pair(ids, pair, merged_id) for ids in sequences]

    def encode(self, value):
        ids = list(value.encode("utf-8"))
        for pair, merged_id in self.merges:
            ids = merge_pair(ids, pair, merged_id)
        return ids

    def decode(self, ids):
        return b"".join(self.vocab[index] for index in ids).decode("utf-8")


def softmax(scores):
    shifted = scores - np.max(scores, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / exps.sum(axis=-1, keepdims=True)


def embedding(table, ids):
    return table[ids]


def mlp(inputs, up, bias, down):
    return np.maximum(inputs @ up + bias, 0) @ down


def causal_attention(q, k, v):
    """NumPy reference with equal query and key lengths."""
    length = q.shape[-2]
    allowed = np.tri(length, dtype=bool)
    scores = (q @ k.swapaxes(-2, -1)) / math.sqrt(q.shape[-1])
    weights = softmax(np.where(allowed, scores, -np.inf))
    return weights @ v, weights


def rope(x, positions, base=10_000):
    """Rotate adjacent pairs in tensors with shape [batch, heads, time, width]."""
    width = x.shape[-1]
    frequencies = base ** (-torch.arange(0, width, 2, device=x.device,
                                          dtype=torch.float32) / width)
    angles = positions[:, None].float() * frequencies
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos),
                       dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, width, query_heads, kv_heads):
        super().__init__()
        if width % query_heads or query_heads % kv_heads or (width // query_heads) % 2:
            raise ValueError("Require even head width and query heads divisible by KV heads")
        self.head_width = width // query_heads
        self.query_heads = query_heads
        self.kv_heads = kv_heads
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, kv_heads * self.head_width, bias=False)
        self.value = nn.Linear(width, kv_heads * self.head_width, bias=False)
        self.output = nn.Linear(width, width, bias=False)

    def forward(self, x, past=None):
        batch, length, _ = x.shape
        offset = 0 if past is None else past[0].shape[-2]
        positions = torch.arange(offset, offset + length, device=x.device)
        q = self.query(x).reshape(batch, length, self.query_heads, self.head_width).transpose(1, 2)
        k = self.key(x).reshape(batch, length, self.kv_heads, self.head_width).transpose(1, 2)
        v = self.value(x).reshape(batch, length, self.kv_heads, self.head_width).transpose(1, 2)
        q, k = rope(q, positions), rope(k, positions)
        if past is not None:
            k = torch.cat((past[0], k), dim=-2)
            v = torch.cat((past[1], v), dim=-2)
        allowed = torch.arange(k.shape[-2], device=x.device) <= positions[:, None]
        group = self.query_heads // self.kv_heads
        attended = F.scaled_dot_product_attention(
            q, k.repeat_interleave(group, dim=1), v.repeat_interleave(group, dim=1),
            attn_mask=allowed,
        )
        return self.output(attended.transpose(1, 2).reshape(batch, length, -1)), (k, v)


class Block(nn.Module):
    def __init__(self, width, query_heads, kv_heads):
        super().__init__()
        self.attn_norm = nn.RMSNorm(width, eps=1e-5)
        self.ffn_norm = nn.RMSNorm(width, eps=1e-5)
        self.attention = Attention(width, query_heads, kv_heads)
        self.gate = nn.Linear(width, 2 * width, bias=False)
        self.up = nn.Linear(width, 2 * width, bias=False)
        self.down = nn.Linear(2 * width, width, bias=False)

    def forward(self, x, past=None):
        attended, cache = self.attention(self.attn_norm(x), past)
        x = x + attended
        normalized = self.ffn_norm(x)
        return x + self.down(F.silu(self.gate(normalized)) * self.up(normalized)), cache


class TinyLM(nn.Module):
    """Unpadded sequences, full precision lab, optional cache per decoder block."""

    def __init__(self, vocab=16, width=32, query_heads=4, kv_heads=2, layers=2):
        super().__init__()
        self.tokens = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList(Block(width, query_heads, kv_heads) for _ in range(layers))
        self.norm = nn.RMSNorm(width, eps=1e-5)
        self.head = nn.Linear(width, vocab, bias=False)
        self.head.weight = self.tokens.weight

    def forward(self, ids, past=None):
        x = self.tokens(ids)
        cache = []
        for index, block in enumerate(self.blocks):
            x, state = block(x, None if past is None else past[index])
            cache.append(state)
        return self.head(self.norm(x)), cache


def next_token_loss(model, ids):
    logits, _ = model(ids[:, :-1])
    return F.cross_entropy(logits.transpose(1, 2), ids[:, 1:])


def dpo_loss(chosen, rejected, ref_chosen, ref_rejected, beta):
    margin = (chosen - rejected) - (ref_chosen - ref_rejected)
    return -F.logsigmoid(beta * margin).mean()


def cache_bytes(cache):
    return sum(tensor.numel() * tensor.element_size() for layer in cache for tensor in layer)


def allowed_continuations(prefix, pieces, choices):
    """Finite-language constraint over strings. Use None as the EOS sentinel."""
    return [
        index for index, piece in enumerate(pieces)
        if (prefix in choices if piece is None else
            bool(piece) and any(choice.startswith(prefix + piece) for choice in choices))
    ]


def constrained_greedy(choices, score):
    """Decode one of a finite set of strings with printable character tokens."""
    pieces = [None, *string.printable]
    prefix = ""
    while True:
        allowed = allowed_continuations(prefix, pieces, choices)
        if not allowed:
            raise ValueError("No representable continuation")
        token = max(allowed, key=lambda index: score(prefix, pieces[index]))
        if pieces[token] is None:
            return prefix
        prefix += pieces[token]
