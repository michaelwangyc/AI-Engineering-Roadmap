"""Run from studio. Isolate the document-ID intervention from other tests."""
import sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"06-Projects/AgentForge"))
import forge

RESET = forge.DOCS["d1"][1]
METRICS = forge.DOCS["d4"][1]


def rank(query, swapped=False, policy="legacy"):
    corpus = forge.DOCS.copy()
    if swapped:
        corpus["d1"], corpus["d4"] = corpus["d4"], corpus["d1"]
    with patch.dict(forge.DOCS, corpus, clear=True):
        candidates = forge.retrieve(query, "blue")
        if policy == "legacy":
            return [corpus[k][1] for k in candidates]
        if policy != "coverage":
            raise ValueError(policy)
        terms = {forge.ALIASES.get(w,w) for w in query.lower().split()}
        evidence = [corpus[k][1] for k in candidates]
        # Re-rank before fitting a single passage. Keep genuine ties explicit.
        scores = {text: len(terms.intersection(text.split())) for text in evidence}
        best = max(scores.values(), default=0)
        return sorted(text for text in scores if scores[text] == best)


def decide(query, swapped, policy):
    rows = rank(query, swapped, policy)
    if not rows or (policy == "coverage" and len(rows) > 1):
        return None
    return rows[0]


if __name__ == "__main__":
    for q in ["cache flush", "cache dashboard", "cache", "storage", "private"]:
        for policy in ["legacy", "coverage"]:
            print(q, policy, [decide(q, swap, policy) for swap in (False,True)])
