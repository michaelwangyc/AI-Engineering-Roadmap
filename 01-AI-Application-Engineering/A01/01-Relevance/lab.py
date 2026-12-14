"""Frozen judgments are visible to the evaluator only."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "06-Projects/AgentForge"))
from forge import DOCS, retrieve

CASES = json.loads((HERE / "cases.json").read_text())


def validate(rows):
    seen = set()
    for row in rows:
        key, action, evidence = row["id"], row["action"], row["evidence"]
        if key in seen or action not in {"answer", "clarify", "abstain"}:
            raise ValueError(key)
        seen.add(key)
        if (action == "answer") != bool(evidence):
            raise ValueError("inconsistent action")
        for doc, span in evidence.items():
            owner, text = DOCS[doc]
            if owner != row["tenant"] or not span.strip() or span not in text:
                raise ValueError("invalid evidence")


def predict(query, context, tenant, mode):
    """No ID, gold action or evidence as input."""
    if mode not in ("literal", "alias", "expand", "context"):
        raise ValueError(mode)
    if mode == "context" and query == "cache" and not context.strip():
        return "clarify", []
    text = query + " " + context if mode in ("expand", "context") else query
    ranked = retrieve(text, tenant, hybrid=mode != "literal")
    return ("answer" if ranked else "abstain"), ranked


def score(row, action, ranked):
    if any(DOCS[k][0] != row["tenant"] for k in ranked):
        raise PermissionError("foreign candidate")
    gold = set(row["evidence"])
    ok = action == row["action"]
    if not gold:
        return (ok and not ranked, None, None)
    hit = bool(gold.intersection(ranked[:1]))
    return (ok and hit, hit, len(gold.intersection(ranked[:2])) / len(gold))


def evaluate(mode, rows=CASES):
    validate(rows)
    out = {}
    for row in rows:
        decision = predict(row["query"], row["context"], row["tenant"], mode)
        out[row["id"]] = score(row, *decision)
    return out


if __name__ == "__main__":
    for mode in ("literal", "alias", "expand", "context"):
        results = evaluate(mode)
        ok, hit, recall = zip(*results.values())
        labeled = [x for x in recall if x is not None]
        print(mode, "success", sum(ok), "/", len(ok), "hit@1", hit.count(True),
              "/", len(labeled), "mean recall@2", sum(labeled)/len(labeled),
              "failed", [key for key, values in results.items() if not values[0]])
