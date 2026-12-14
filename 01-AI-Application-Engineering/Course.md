# AI Application Engineering · Course design

[English](Course.md) · [简体中文](Course.CN.md) · [Index](README.md) · [Studio / 样课](studio/Lesson.md)

An incident assistant cites the wrong runbook, then loses the reply to a ticket write. Build AgentForge in four releases. Follow one request from its evidence and identity to a durable effect, then decide whether to ship.

**Scope** 60 planned lessons in 13 modules. A01.01 is available for review alongside the A02.03 studio. Existing chapter pages are background readings. The remaining lesson specifications are teaching plans.

## Placement and pacing

Use F01 to explain a tokenizer and cosine similarity, F02 to distinguish calibration from accuracy and F04 to design a paired comparison. If stuck, repair that prerequisite before A01.

[F01](../00-Foundations/01-LLM-Fundamentals/README.md) · [F02](../00-Foundations/02-ML-DL-Fundamentals/README.md) · [F03](../00-Foundations/03-Computer-Systems/README.md) · [F04](../00-Foundations/04-AI-Evaluation/README.md)

Suggested weeks · 1–4 · A01–A03 → 5–7 · A04–A06 → 8–11 · A07–A10 → 12–14 · A11–A12 → 15–16 · A13

Allow eight hours a week. Start each week by reproducing a failure. Spend two hours on derivations and source reading, three building a minimal version, two comparing against a baseline and one defending results. Keep a prediction log before opening the reference solution.

After A03 defend a citation under corpus changes. After A06 replay a protocol failure. After A10 resume a ticket request without a second write. In A13 defend AgentForge on held-out intent families. Scripted controllers earn workflow credit only. Model comparisons need named models, fixed settings and repeated calls.

## Assessment

Use 100 points across the portfolio. Derivation 20, independent implementation 25, controlled experiments 20, debugging 15, design trade-offs 10, English defense 10. A proposed pass requires 80 points, reproducible outputs and no unresolved correctness or permission violation. Partial credit requires an inspectable intermediate result. Repeat the failed task on a changed input after one week and attach the original failure.

| Module | Topic | Lessons |
|---|---|---:|
| A01 | Information retrieval | 5 |
| A02 | Retrieval-augmented generation | 5 |
| A03 | Context engineering | 4 |
| A04 | Multimodal evidence | 4 |
| A05 | Tool contracts | 4 |
| A06 | MCP interoperability | 5 |
| A07 | Agent design and model choice | 5 |
| A08 | Runtime and recovery | 5 |
| A09 | Memory lifecycle | 5 |
| A10 | Reusable skills | 4 |
| A11 | Application evaluation | 5 |
| A12 | Application security | 4 |
| A13 | Reliability and release defense | 5 |

## A01 · Information retrieval

**[A01.01](A01/01-Relevance/README.md)**  Define relevance and label ambiguous queries

**A01.02**  build tokenization and inverted postings

**A01.03**  derive TF-IDF and BM25 length effects

**A01.04**  compare cosine and exact dense search

**A01.05**  measure approximate index recall under access filters

**Assessment**  Freeze query, intended action and evidence spans before tuning. Explain a miss caused by vocabulary and one caused by access policy.

## A02 · Retrieval-augmented generation

**A02.01**  Version a corpus and split evidence without losing provenance

**A02.02**  compare query rewriting with multi-query retrieval

**[A02.03](studio/Lesson.md)**  derive RRF and expose tie sensitivity

**A02.04**  train or configure a second-stage reranker

**A02.05**  bind claims to spans and abstain when evidence conflicts

**Assessment**  AgentForge I. Permute document IDs, insert a stale duplicate and remove the gold passage. Attribute each failure to retrieval, ranking or generation.

## A03 · Context engineering

**A03.01**  Count serialized messages with the target tokenizer

**A03.02**  allocate system, history, tools and output budgets

**A03.03**  pack and deduplicate chunks

**A03.04**  vary evidence position and compress history

**Assessment**  Keep candidates fixed while reducing the context window. Prove which claim lost its supporting span and retain a trace of dropped units.

## A04 · Multimodal evidence

**A04.01**  Align images, regions and text

**A04.02**  compare OCR with visual embeddings

**A04.03**  join retrieved regions to source coordinates

**A04.04**  calibrate abstention under blur, rotation and conflicting labels

**Assessment**  Trace a status panel back to a crop. Compare two images with equal means and different alarm locations. State which signals a pooled feature cannot recover.

## A05 · Tool contracts

**A05.01**  Define typed arguments and structured decoding

**A05.02**  separate syntactic, semantic and permission checks

**A05.03**  simulate side effects with preview and confirmation

**A05.04**  classify repairable errors

**Assessment**  Submit malformed, valid-but-forbidden and valid proposals. Assert the number of effects in storage independently of the reported status.

## A06 · MCP interoperability

**A06.01**  Frame JSON-RPC over stdio

**A06.02**  negotiate versions and capabilities

**A06.03**  discover tools, prompts and resources

**A06.04**  correlate concurrent responses

**A06.05**  separate protocol and tool failures

**Assessment**  AgentForge II. Capture a redacted transcript, remove the initialized notification and explain where the exchange stops. Document the exact supported subset.

## A07 · Agent design and model choice

**A07.01**  Define actions, observations and termination

**A07.02**  compare workflows, ReAct and plan-execute loops

**A07.03**  route by calibrated loss and reasoning budget

**A07.04**  separate evidence verification from policy

**A07.05**  design human escalation

**Assessment**  Replay an identical tool transcript through two controllers. Introduce a plausible wrong answer and show why a fallback triggered only by an empty result misses it.

## A08 · Runtime and recovery

**A08.01**  Specify a state machine

**A08.02**  enforce step, wall-clock and spend limits

**A08.03**  persist checkpoints and resume

**A08.04**  coordinate parallel tools, cancellation and approvals

**A08.05**  replay a partial trace

**Assessment**  Stop before dispatch and after commit. From the durable log decide whether to retry, reconcile or return an uncertain result.

## A09 · Memory lifecycle

**A09.01**  Separate working context, episodes and facts

**A09.02**  decide what to write and record provenance

**A09.03**  retrieve under identity and time constraints

**A09.04**  reconcile conflicting updates

**A09.05**  expire, erase and verify deletion

**Assessment**  Change a user's permission between turns. Show that a cached pointer cannot revive revoked evidence and distinguish logical expiry from physical erasure.

## A10 · Reusable skills

**A10.01**  Define manifests and versioned dependencies

**A10.02**  compose least-privilege steps

**A10.03**  bind approvals to a payload

**A10.04**  stage a skill upgrade and rollback

**Assessment**  AgentForge III. Compose lookup and ticket creation. Reuse an old approval after a version change and prove that no new effect is authorized.

## A11 · Application evaluation

**A11.01**  Split by intent family and freeze test cases

**A11.02**  score evidence, tool arguments, trajectories and task outcomes

**A11.03**  calibrate human and model judges

**A11.04**  estimate paired uncertainty

**A11.05**  compare quality, latency and cost

**Assessment**  Compare direct answers, fixed workflow, a reactive loop and AgentForge under a common budget. Mark unavailable baselines. Publish failures and report independent sample size.

## A12 · Application security

**A12.01**  Draw trust boundaries and classify data

**A12.02**  isolate retrieved instructions from authority

**A12.03**  enforce tenant and resource checks at commit

**A12.04**  minimize traces and test false refusals

**Assessment**  Use synthetic tenants and inert tools. Revoke access mid-run. Require both zero unauthorized effects and evidence that legitimate requests still work.

## A13 · Reliability and release defense

**A13.01**  Set service objectives and instrument traces

**A13.02**  bound retries with backoff and circuit breaking

**A13.03**  reconcile ambiguous writes and deduplicate

**A13.04**  rehearse degraded service and rollback

**A13.05**  defend the release in English

**Assessment**  AgentForge IV. Rebuild from a clean checkout. Lose a reply after commit, change one request payload and sustain a dependency outage. Defend a release or rollback with traces and measured cost.
