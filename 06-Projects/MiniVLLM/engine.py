"""PyTorch decoder with fixed-size KV pages and continuous admission. Run from any cwd."""
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "00-Foundations/01-LLM-Fundamentals"))
from fundamentals import TinyLM


class Pages:
    """Store [K or V, layer, page, KV head, position, channel] for TinyLM."""
    def __init__(self, model, count, size):
        if min(count, size) < 1:
            raise ValueError("positive page count and size required")
        attention = model.blocks[0].attention
        self.size = size
        self.free = list(reversed(range(count)))
        self.data = model.tokens.weight.new_empty(
            2, len(model.blocks), count, attention.kv_heads, size, attention.head_width)

    def reserve(self, tokens):
        needed = (tokens + self.size - 1) // self.size
        if needed > len(self.free):
            return None
        return [self.free.pop() for _ in range(needed)]

    def store(self, table, offset, state, row):
        # Model returns old and new KV. Copy only the new positions into owned pages.
        length = state[0][0].shape[-2]
        for pos in range(offset, length):
            page, slot = divmod(pos, self.size)
            for layer, pair in enumerate(state):
                for kind, tensor in enumerate(pair):
                    self.data[kind, layer, table[page], :, slot] = tensor[row, :, pos]

    def gather(self, batch):
        length = batch[0].length
        tables = [s.pages[:(length+self.size-1)//self.size] for s in batch]
        layers = []
        for layer in range(self.data.shape[1]):
            pair = []
            for kind in range(2):
                # Advanced indexing gathers [batch,pages,heads,size,width].
                pieces = self.data[kind, layer][torch.tensor(tables, device=self.data.device)]
                packed = pieces.transpose(1, 2).flatten(2, 3)
                pair.append(packed[:, :, :length])
            layers.append(tuple(pair))
        return layers


@dataclass(eq=False)
class Sequence:
    prompt: tuple
    budget: int
    pages: list = field(default_factory=list)
    generated: list = field(default_factory=list)
    times: list = field(default_factory=list)
    length: int = 0


class Engine:
    def __init__(self, model, pages=64, page_size=4, max_batch=4, chunk=8):
        if min(max_batch, chunk) < 1:
            raise ValueError("positive batch and chunk sizes required")
        self.model = model.eval()
        self.pool = Pages(model, pages, page_size)
        self.max_batch = max_batch
        self.chunk = chunk

    @classmethod
    def from_checkpoint(cls, path, **scheduler):
        """Load a local TinyLM architecture and weights onto CPU before scheduling."""
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model = TinyLM(**saved["architecture"])
        model.load_state_dict(saved["weights"], strict=True)
        return cls(model, **scheduler)

    @torch.inference_mode()
    def generate(self, requests, eos=None):
        """Synchronous workload. All requests arrive at time zero; no shared mutable callers."""
        items = [Sequence(tuple(prompt), budget) for prompt, budget in requests]
        capacity = len(self.pool.free)*self.pool.size
        for seq in items:
            if not seq.prompt or seq.budget<1 or len(seq.prompt)+seq.budget-1>capacity:
                raise ValueError("invalid or unschedulable request")
            if any(i<0 or i>=self.model.tokens.num_embeddings for i in seq.prompt):
                raise ValueError("token outside vocabulary")
        pending = deque(items)
        active = []
        start = perf_counter()
        try:
            while pending or active:
                while pending and len(active)<self.max_batch:
                    seq = pending[0]
                    table = self.pool.reserve(len(seq.prompt)+seq.budget-1)
                    if table is None:
                        break
                    seq.pages = table
                    active.append(pending.popleft())
                groups = defaultdict(list)
                for seq in active:
                    inputs = seq.prompt[seq.length:seq.length+self.chunk] or (seq.generated[-1],)
                    groups[seq.length,len(inputs)].append((seq,inputs))
                for (offset,width), group in groups.items():
                    batch = [seq for seq,_ in group]
                    ids = torch.tensor([tokens for _,tokens in group], device=self.pool.data.device)
                    logits,state = self.model(ids,self.pool.gather(batch) if offset else None)
                    for row,seq in enumerate(batch):
                        self.pool.store(seq.pages,offset,state,row)
                        seq.length += width
                        if seq.length >= len(seq.prompt):
                            token = int(logits[row,-1].argmax())
                            seq.generated.append(token)
                            seq.times.append(perf_counter()-start)
                            if token==eos or len(seq.generated)==seq.budget:
                                self.pool.free.extend(seq.pages)
                                seq.pages.clear()
                                active.remove(seq)
        finally:
            for seq in active:
                self.pool.free.extend(seq.pages)
                seq.pages.clear()
        return items


if __name__ == "__main__":
    torch.manual_seed(17)
    torch.set_num_threads(1)
    engine = Engine(TinyLM())
    for result in engine.generate([([1,2,3],4),([4,5],3)]):
        print(result.prompt, result.generated)
