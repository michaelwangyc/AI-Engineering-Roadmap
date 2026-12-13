# MiniVLLM · CPU inference engine

[简体中文](README.CN.md) · [I05](../../02-AI-Infrastructure/I05-LLM-Inference-Engine.md) · [I10](../../02-AI-Infrastructure/I10-Capstone-and-Interview-Mastery.md)

## Run and reproduce

Activate the [Infra lab environment](../../02-AI-Infrastructure/README.md) and run `python engine.py` from this directory. The entry point fixes seed 17, initializes the small F01 decoder, and prints greedy continuations for two prompts. From the Infra directory run `python -m unittest -v test_infra` for parity and failure tests, `python labs.py` for a mixed-length replay, and `python performance.py` for a paired concurrency comparison.

## Request contract

Input is an iterable of (nonempty token-ID sequence, positive generation budget) pairs. All requests arrive together. Returned states maintain input order and include generated IDs and emission times in seconds from the start of scheduling. Pass a single EOS ID to stop individual sequences early. The CPU model uses unpadded token IDs and greedy sampling. A call is synchronous and owns its scheduler state until it returns.

```python
import torch
from engine import Engine, TinyLM

torch.manual_seed(17)
model = TinyLM().eval()
engine = Engine(model, pages=24, page_size=4, max_batch=3, chunk=4)
rows = engine.generate([([1, 2, 3], 5), ([3, 1], 2)])
assert [len(row.generated) for row in rows] == [5, 2]
```

For a local checkpoint, save a dictionary containing `architecture` (TinyLM constructor arguments) and `weights` (its state dictionary). Load with `Engine.from_checkpoint(path, pages=24)`. The tested loader maps tensors to CPU and requires matching parameter names and shapes.

## How to inspect the implementation

1. `Pages.reserve` acquires whole physical pages. The table maps logical page numbers to physical slots. Reserving the maximum lifetime demand prevents an active sequence exhausting the pool mid-decode. It can waste capacity or make a large pending request block shorter ones.
2. `Engine.generate` admits work while slots and pages are available. Each tick groups equal cached lengths and input widths. Chunks of a prompt extend the cache; the final prompt chunk emits the first output token. Later steps consume one generated token each.
3. `Pages.store` copies new KV positions only. `Pages.gather` materializes a dense batch for the reference attention operator. This copy and the fixed pool are visible implementation costs; a native paged-attention GPU kernel would instead consume block tables directly.
4. EOS, budget exhaustion and exceptions release ownership. The tests compare logits after a multi-token append, token sequences against full-prefix generation, checkpoint restoration and free-page inventory after failure.

## Project defense

Try page size two with a three-token prompt. Trace logical positions 0, 1 and 2 into physical pages and then force an exception before the model returns. Explain which reservations must be released, and why stale payload bytes cannot be read by a newly admitted request before it has written those positions. Use equal model weights and prefixes when comparing engines.

The CPU milestones are implemented and tested. Native GPU paged attention, CUDA Graph replay, online multi-tenant serving and cross-node recovery are extension stages. The local two-process KV handoff is a separate executable experiment in [distributed_lab.py](../../02-AI-Infrastructure/distributed_lab.py). [Measured results](../../02-AI-Infrastructure/Quality-Audit.md)

[One-command hardware validation and Apple GPU results](../../02-AI-Infrastructure/hardware/README.md)
