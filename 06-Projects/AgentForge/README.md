# AgentForge · Incident assistant

[简体中文](README.CN.md) · [Course](../../01-AI-Application-Engineering/README.md) · [Results](../../01-AI-Application-Engineering/Quality-Audit.md)

## Reproduce

From the repository root with CPython 3.12, standard library only. Keep F04 in the checkout. The fixture needs no network or API key.

```bash
cd 06-Projects/AgentForge
python3 -B -m unittest -v
python3 -B experiment.py
python3 -B comparison.py
python3 -B - <<'PY'
from forge import Forge, assist
a = Forge()
print(assist(a, "flush", .6, 4, skill="ticket", request="incident-7",
             scopes=("read","write"), fault="after"))
print(a.db.execute("select count(*) from tickets").fetchone())
a.db.close()
PY
```

## System design

The host supplies a trusted tenant, user, request ID and grants. The review branch translates flush to reset and fuses ranks inside the blue partition. Five word slots buy d1 and its ID. Only a proposal in that pack can reach the ticket transaction. An injected reply loss causes replay under the same key. Expect two ticket attempts, one row and a verified d1. Verification rereads the text after the transaction. It cannot roll a ticket back or prove that a runbook is correct.

[Core](forge.py) exposes run for deterministic execution and assist for routing and verification. [Server](server.py) exposes a local blue-only MCP subset over newline JSON. The integrated verifier uses an in-process session. [Tests](test_forge.py) also exercise an actual subprocess and file-backed restart. Use synthetic inputs only. The fixture stores query text locally and has no authentication service.

## Experiment contract

[Experiment](experiment.py) freezes eight query/ID pairs, one deliberately unanswerable. Change only alias expansion, then only packing budget, then attempt count under each fault. [Comparison](comparison.py) charges one synthetic credit for lexical and four for review. Adaptive runs review only after a miss. A verified answer still needs a gold ID match. Report refusals separately and count a successful abstention only on unknown. All calls use fixed observations. No paid model, learned policy or production transport is exercised.

## Defense

Explain why a perfect citation ratio can coexist with missed tasks. Demonstrate the difference between an unknown result and a failed write. Design an experiment with held-out intents, fixed models and a shared tool budget before making a claim about reasoning quality. See the [answer key](../../01-AI-Application-Engineering/Answers.md#a11).
