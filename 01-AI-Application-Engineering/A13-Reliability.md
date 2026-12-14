# A13 · Reliability

[English](A13-Reliability.md) · [简体中文](A13-Reliability.CN.md) · ← [A12-Application-Security](A12-Application-Security.md) · [目录 / Index](README.md) · [Index](README.md) →

## Overview and motivation

A timeout after a ticket insert looks identical to one before it. Reliability depends on making a repeated intent safe under ambiguous outcomes.

**Prerequisite** · [11-Distributed-Systems-Fundamentals](../00-Foundations/03-Computer-Systems/11-Distributed-Systems-Fundamentals.md)

**Learning objectives and outline** · Trace the decision below, derive its rule on paper, then reproduce `test_replay` and defend a change to the design.

## Mechanism

Choose a stable request ID before attempting a write. Within a transaction insert under a unique tenant and request pair. Compare stored user, query and document with the proposed payload. An identical retry can reuse the row. A changed payload produces conflict. On restart reopen the same database before retrying.

## Derivation

With independent timeout probability q per attempt and at most two attempts, the first always runs and the second runs with probability q. Both must time out for an unresolved reply. Count attempts separately from committed rows.

```math
\mathbb E[N]=1(1-q)+2q=1+q,\qquad P(\text{unresolved})=q^2
```

## Worked example

For hypothetical q=0.2 expect 1.2 attempts and 0.04 unresolved probability. In the deterministic after fault the first attempt commits one row but loses its reply. The second sees the same key and returns success. Two attempts produce one ticket. With one attempt the caller sees unknown despite the row.

## Hands-on implementation

[AgentForge](../06-Projects/AgentForge/README.md) · [forge.py](../06-Projects/AgentForge/forge.py) · [Tests](../06-Projects/AgentForge/test_forge.py)

From the repository root, enter the lab and predict the output before running this probe.

```bash
cd 06-Projects/AgentForge
python3 -B -m unittest test_forge.TestForge.test_replay
python3 -B - <<'PY'
from forge import *
a = Forge()
print(a.run("disk",skill="ticket",scopes=["read","write"],fault="after"))
a.db.close()
PY
```

Observed on Python 3.12

```text
{'status': 'ok', 'trace': ['search', 'ticket', 'timeout', 'ticket'], 'citation': 'd2', 'answer': 'disk alert rotate logs'}
```

## Reading the regression test

Run the replay test with a temporary file. Closing the first connection removes any in-process explanation for deduplication. Try a different request key on the second call and predict why a new row is legitimate under this contract.

```python
def test_replay(self):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/"db"
        a = Forge(path)
        self.assertEqual(a.run("disk",steps=1,fault="after",**WRITE)["status"],"unknown")
        a.db.close()
        b = Forge(path)
        self.addCleanup(b.db.close)
        self.assertEqual(b.run("disk",**WRITE)["status"],"ok")
        self.assertEqual(b.run("cache",**WRITE)["status"],"conflict")
        self.assertEqual(b.db.execute("SELECT count(*) FROM tickets").fetchone()[0],1)
```

## Engineering trade-offs and summary

Correlated outages defeat the square-law estimate. Add jitter, a retry budget and a circuit breaker. SQLite uniqueness protects local rows only. External effects require downstream deduplication or reconciliation. Replays still refresh local memory.

## Independent exercise

If the second timeout probability given the first is 0.9, keep the first at 0.2. Recompute.

## Interview · Reliability

1. What does idempotency cover?
2. Derive the worked result. Which assumption can fail?
3. How would you implement the decision tested by `test_replay`?
4. When do retries amplify failure?
5. Why did replay conflict?
6. How would you extend this to external tools?
7. If the second timeout probability given the first is 0.9, keep the first at 0.2. Recompute.

[Answers / 参考答案](Answers.md#a13) · [Primary reading / 原始资料](https://aws.amazon.com/builders-library/making-retries-safe-with-idempotent-APIs/)

[English](A13-Reliability.md) · [简体中文](A13-Reliability.CN.md) · ← [A12-Application-Security](A12-Application-Security.md) · [目录 / Index](README.md) · [Index](README.md) →
