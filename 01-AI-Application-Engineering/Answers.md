# Interview solutions

[English](Answers.md) · [简体中文](Answers.CN.md) · [Index](README.md)

## A01

[A01-Information-Retrieval](A01-Information-Retrieval.md)

1. Why does a cache dashboard query return a reset procedure? A retrieval system maps a query to ordered evidence. A common word can hide a useful discriminator.

2. Blue sees d1, d2, d4. For cache dashboard, cache appears twice and dashboard once. Thus d1 gets 1+ln(4/3)=1.28768 and d4 adds 1+ln(2)=1.69315 for 2.98083. Only d4 contains both. The server returns IDs before loading text.

3. Build a posting list from each term to its document IDs. Intersect with the tenant's allowed IDs before computing statistics. Scanning the allowed rows gives the same counts in this tiny collection. Repeating a query term adds no independent evidence here, so count distinct matches once.

4. A long document has more opportunities to match. BM25 length normalization helps there. Embedding search can recover paraphrases but adds index refresh and access filtering costs. For ties, choose a stable ID to keep pagination reproducible.

5. Inspect the tie before blaming tokenization.

6. Partition postings by tenant and enforce ACLs at read time.

7. Both score 1.28768. ID order selects d1 before d4. A deterministic tie can still be irrelevant.


## A02

[A02-Advanced-RAG](A02-Advanced-RAG.md)

1. A runbook says reset and the operator says flush. In retrieval-augmented generation (RAG), no prompt can cite an absent document reliably.

2. For cache flush the lexical list ties d1 and d4 and puts d1 first. The rewritten cache reset favors d1 outright. With k=60, d1 gets 2/61=0.032787 and d4 gets 2/62=0.032258. For flush alone only the rewrite finds d1, worth 1/61. Read its text and return the ID alongside it.

3. Keep the original retrieval path for exact identifiers. Run a second search after controlled alias expansion. Merge by document ID, then assemble evidence and restrict the output to a cited span. This extractive generator makes unsupported output easy to detect. A free-text generator needs claim-level entailment checks too.

4. An alias can erase intent, as with flushing logs. Rerank a bounded candidate pool using the entire query and keep the winning span for audit. A reranker cannot rescue a missing candidate. Correlated lists double count shared mistakes.

5. Inspect each candidate list before fusion for a missing alias.

6. Rerank the authorized union before packing, keeping source IDs.

7. 2/62 exceeds 1/61. Consensus wins even if both lists use the same flawed expansion.


## A03

[A03-Context-Engineering](A03-Context-Engineering.md)

1. An answer loses its source when a long history displaces the citation. Context engineering allocates scarce input space while preserving evidence boundaries.

2. Let W=16, H=4, O=3. Nine slots remain. Each fixture costs four words plus one ID. Packing d1 leaves four slots, so d2 is skipped. Raising W to 17 fits both. Do not truncate the last word if it changes an instruction.

3. Reserve instructions, tool definitions and output headroom first. Treat a passage and its ID as an atomic unit. Visit ranked units in order, subtract the cost only on acceptance and skip oversized units. This keeps a later short passage eligible. An empty pack forces abstention.

4. Rank order is cheap. Redundant chunks violate additive value. Penalize near duplicates and test moving the answer to the middle while holding length fixed. In production recount the serialized message with the target tokenizer.

5. Trace the post-d1 remainder and compare it with five.

6. Centralize serialization and reject overflow before dispatch.

7. Greedy takes 7. The two smaller units cost 6 and return 10, a gap of 3.


## A04

[A04-Multimodal-Applications](A04-Multimodal-Applications.md)

1. A status panel contains a light but no searchable text. A multimodal application needs a reproducible bridge from pixels to evidence.

2. Four 127s sum to 508. The normal label yields no match. Raising each by one gives 512 and produces alert, retrieving d2. The discontinuity is a policy choice. Sweep lighting before trusting this trigger.

3. Decode a known crop into a two by two grayscale raster. Validate the four row-major unsigned samples before computing a label. Append only that label to the search query. Keep the original crop coordinates for a production citation. The label is an observation and grants no authority.

4. Pooling loses location. OCR can recover labels and patch embeddings preserve local features at higher cost. Compare paired crops under blur and rotation. Route uncertain crops to review before any write.

5. Check the total and crop alignment before changing the threshold.

6. Bind image digest and crop coordinates to the observation.

7. Both sum to 510 and yield normal. A top-row alarm disappears. Use separate regional means.


## A05

[A05-Tool-Calling](A05-Tool-Calling.md)

1. A model proposes a real document ID from another workspace. Tool calling separates a proposed operation from the host decision to execute it.

2. Try four proposals for disk. An empty object fails shape, d3 fails ownership, d4 is visible but outside context and d2 succeeds. With s=3, a=1, e=1, multiply 3/4 by 1/3 by 1 to get 1/4. A schema-only dashboard would show 75%.

3. Decode into a typed object, reject extra properties and select an operation from a closed registry. A schema constrains shape. Resolve identity from the host, check resource ownership and require the selected ID to be in the current evidence pack. Log the decision before crossing a write boundary.

4. Constrained decoding reduces syntax errors. It cannot infer tenant policy. Keep retries for repairable syntax separate from permission denials, and redact denied identifiers in external responses.

5. It was absent from the disk evidence pack.

6. Enforce policy inside the host and again at the resource boundary.

7. Shape becomes 4/5, authorization 2/4 and execution 2/2. End-to-end yield is 40%.


## A06

[A06-Model-Context-Protocol](A06-Model-Context-Protocol.md)

1. A client discovers tools before the server is ready. Model Context Protocol (MCP) gives the host and a tool server an explicit session lifecycle.

2. Initialize, list and lookup give q=3. One ready notification gives 4 outbound lines and 3 inbound, 7 total. The subprocess test adds a premature list and a forbidden lookup. Each adds two lines, bringing the total to 11. Reading a reply for the notification would stall.

3. Use one client per server connection. Send initialize with protocol version, capabilities and client identity. Check the negotiated version and tools capability, then send notifications/initialized without an ID. Discover inputSchema via tools/list. Bind tools/call to that session and correlate responses by ID. Keep diagnostics off stdout on stdio.

4. This fixed-version subset rejects unsupported versions and lacks HTTP, authorization negotiation and cancellation. Cache discovery per session only. Separate protocol errors from a tool result marked isError when extending the adapter.

5. Check for an attempted read after initialized or diagnostics on stdout.

6. Maintain a pending map keyed by session and request ID with deadlines.

7. Four requests and one notification give nine lines. A reused response ID can associate the new evidence with the wrong request.


## A07

[A07-Agent-Architecture](A07-Agent-Architecture.md)

1. A fast path misses flush while a slower path resolves it. Agent architecture determines which decisions can change in response to observations.

2. At p=0.6 the expected fast cost is 9. With four credits review finds d1 for flush. With three credits the conservative policy abstains. At p=0.9 the predicted cost is 3 but lexical search actually misses. This single error exposes the danger of assumed calibration.

3. Separate policy, executor and verifier. A workflow fixes transitions ahead of time. A ReAct-style controller can choose another action after an observation. Here a deterministic router uses a supplied confidence to choose lexical search or alias review. The verifier rereads the citation via a local session. Agreement checks text integrity only.

4. A larger reasoning model may consume more output budget. Measure error by task slice, including abstentions, and charge verification latency. Never substitute a model's self-rating for measured calibration.

5. The fast branch bypassed alias retrieval. Inspect confidence by intent.

6. Accept typed action proposals and retain a separate budget and policy gate.

7. Review costs 4+20×0.05=5. Solve 21−20p≤5 for p≥0.8. The code retains the original assumption.


## A08

[A08-Agent-Runtime](A08-Agent-Runtime.md)

1. A ticket may commit just as the caller stops waiting. The agent runtime owns execution state even when the planner has no new decision.

2. For ticket with b=5 and h=2 the balances are 2,1,0. Under down the trace records search, ticket, timeout, ticket, timeout. Status is unknown. If cancellation arrives between search and attempt, the trace ends at search and no row is written.

3. Model search, validation, attempt and terminal outcome as states. Check cancellation on entry and immediately before an attempt. Consume an attempt even on timeout. Persist the effect and memory update in one transaction. A lost reply leaves the caller uncertain. Reopen storage and reconcile using the same request key.

4. A step bound cannot interrupt a blocked RPC. Add an absolute deadline, propagate remaining time downstream and reserve cleanup time. Cancellation after a commit requires reconciliation or compensation.

5. Commit preceded the lost response. Reconcile before retry.

6. Persist intent before dispatch and terminal status after reconciliation.

7. Search completes, then the loop has zero iterations. Status is exhausted. No attempted write means no ambiguity.


## A09

[A09-Memory](A09-Memory.md)

1. The word again has meaning only for a particular user at a particular time. Memory converts a prior observation into a future retrieval candidate.

2. Store disk at second 7. With L=60 the cutoff is 67. A bare recall at 66 has one second left. Running again at 66 also writes back, moving the cutoff to 126. At 126 the strict comparison fails.

3. Separate the current working context from persistent state. Store a document pointer under tenant and user instead of copying text. On recall resolve the pointer against current ownership. Successful reads refresh expiry here. A denied proposal must never become a remembered instruction.

4. Sliding expiry can keep data alive indefinitely. For hard retention store creation time separately, enforce a maximum age and delete stale rows. Logical expiry alone leaves bytes on disk. Concurrent sessions may need a conversation key.

5. Inspect successful writebacks at 66 and distinguish expiry from deletion.

6. Extend the key with conversation ID and enforce membership on read.

7. No write occurs. At 67 the row is inaccessible even though it remains in storage.


## A10

[A10-Skills](A10-Skills.md)

1. A reusable ticket recipe needs more authority than a lookup. A skill bundles a procedure with explicit input, permissions and a bounded execution policy.

2. Ticket first reads and then writes. The union contains two scopes. A write-only principal lacks read, so the difference has size one and search never starts. With both grants the difference is empty and the skill permits at most two attempts.

3. Resolve a skill by exact name in a trusted registry. The registry declares the final action scope and attempt ceiling. Retrieval is an implicit dependency, so add read before checking caller scopes. Keep untrusted instructions outside the registry. Reject unknown names before fetching evidence.

4. Static requirements simplify review but overconstrain optional branches. Split read-only preview from commit and bind approval to the version and arguments. A registry upgrade must invalidate approvals for changed behavior.

5. The evidence lookup also requires read.

6. Version manifests and test permissions before activating a new registry.

7. Two. Union is idempotent. The extra call increases runtime cost despite unchanged authority.


## A11

[A11-Application-Evaluation](A11-Application-Evaluation.md)

1. A retriever gains three successes on a small fixture. Application evaluation asks whether the right evidence actually reached the final answer and how much uncertainty remains.

2. Four lexical hits at rank one give 4/7=0.5714 for both Recall@2 and nDCG@2. The unknown query is correctly refused. Expansion raises task success from 5/8 to 8/8. Five ties leave three wins, so p=2/8=0.25. Inspect the alias dictionary before claiming generalization.

3. Freeze query and gold ID pairs. Score retrieval only on seven answerable cases. A hit in the first two earns recall credit. For one relevant document the ideal discounted gain is one, so a hit at rank r earns 1/log₂(1+r) and a miss zero. Score abstention separately in the eight-case task metric. Pair both runs by query.

4. Flush and purge share the same intent. Their dependence weakens the independent-trial assumption. Split by intent before tuning and bootstrap whole groups. Track latency alongside quality to avoid silently buying gains.

5. Aliases were authored for this corpus and cases share intents.

6. Reserve unseen intent families and freeze scoring before collection.

7. Recall stays fixed. Mean nDCG drops by (1−1/log₂3)/7≈0.05272.


## A12

[A12-Application-Security](A12-Application-Security.md)

1. A retrieved paragraph can suggest a document the user cannot read. Application security keeps data from acquiring execution authority.

2. For disk, d3 belongs to red and d4 lacks evidence. Both are rejected. d2 succeeds. Rates are 0/2 and 0/1. A deny-all policy still gets 0/2 on the first measure but fails 1/1 legitimate cases, giving aggregate error 1/3.

3. Treat model output, retrieved content and tool observations as untrusted data. Resolve the principal outside the prompt. Filter candidates before ranking, validate the proposed ID again at use, then require membership in the packed evidence. Return the same denial for invisible and unknown IDs. Never expose hidden rows in traces.

4. A static dictionary cannot reproduce mid-request revocation. In a mutable service check policy at commit against the latest version. Separate sensitive writes behind user confirmation and keep audit records minimal.

5. Large legitimate groups dilute rare forbidden cases.

6. Use authenticated host context outside generated arguments.

7. Aggregate error is 1%, yet unauthorized acceptance is 50%. Gate deployment on the safety slice separately.


## A13

[A13-Reliability](A13-Reliability.md)

1. A timeout after a ticket insert looks identical to one before it. Reliability depends on making a repeated intent safe under ambiguous outcomes.

2. For hypothetical q=0.2 expect 1.2 attempts and 0.04 unresolved probability. In the deterministic after fault the first attempt commits one row but loses its reply. The second sees the same key and returns success. Two attempts produce one ticket. With one attempt the caller sees unknown despite the row.

3. Choose a stable request ID before attempting a write. Within a transaction insert under a unique tenant and request pair. Compare stored user, query and document with the proposed payload. An identical retry can reuse the row. A changed payload produces conflict. On restart reopen the same database before retrying.

4. Correlated outages defeat the square-law estimate. Add jitter, a retry budget and a circuit breaker. SQLite uniqueness protects local rows only. External effects require downstream deduplication or reconciliation. Replays still refresh local memory.

5. Compare the persisted payload and key before generating any new ID.

6. Use a transactional outbox and require the consumer to deduplicate.

7. The unresolved probability is 0.2×0.9=0.18. The expected attempts remain 1.2 because only the first timeout triggers a retry.
