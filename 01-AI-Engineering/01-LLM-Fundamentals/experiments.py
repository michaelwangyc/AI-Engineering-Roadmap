"""Controlled CPU lab. All values printed here are measured in this run."""
import platform
from statistics import median
from time import perf_counter

import numpy as np
import torch

from fundamentals import ByteBPE, TinyLM, cache_bytes, next_token_loss


@torch.inference_mode()
def replay(model, ids, cached):
    prompt_length = 32
    logits, cache = model(ids[:, :prompt_length])
    tail = [logits[:, -1:]]
    for end in range(prompt_length + 1, ids.shape[1] + 1):
        if cached:
            logits, cache = model(ids[:, end - 1:end], cache)
        else:
            logits, cache = model(ids[:, :end])
        tail.append(logits[:, -1:])
    return torch.cat(tail, dim=1), cache_bytes(cache)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(17)
    print(f"{platform.system()} {platform.machine()}, torch={torch.__version__}, numpy={np.__version__}")
    tokenizer = ByteBPE(["banana banana", "banana bandana"], 8)
    for value in ["banana banana", "中文 banana"]:
        print(f"{value!r}: bytes={len(value.encode())}, tokens={len(tokenizer.encode(value))}")
    ids = torch.randint(16, (1, 96))
    for heads in (1, 2, 4):
        model = TinyLM(kv_heads=heads).eval()
        uncached, _ = replay(model, ids, False)
        cached, size = replay(model, ids, True)
        torch.testing.assert_close(cached, uncached, atol=1e-5, rtol=1e-5)
        times = {False: [], True: []}
        for trial in range(8):
            for mode in (False, True) if trial % 2 == 0 else (True, False):
                start = perf_counter()
                replay(model, ids, mode)
                times[mode].append((perf_counter() - start) * 1000)
        print(f"KV heads={heads}: bytes={size}, max_abs={(cached - uncached).abs().max():.3g}, "
              f"prefix_recompute_ms={median(times[False]):.2f}, cached_ms={median(times[True]):.2f}")
    model = TinyLM()
    sample = torch.arange(33).remainder(4).unsqueeze(0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
    initial = next_token_loss(model, sample).item()
    for _ in range(40):
        optimizer.zero_grad()
        next_token_loss(model, sample).backward()
        optimizer.step()
    print(f"Repeated-sequence training loss: {initial:.4f} -> {next_token_loss(model, sample).item():.4f}")


if __name__ == "__main__":
    main()
