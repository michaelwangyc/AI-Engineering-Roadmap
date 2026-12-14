# A02.03 · When an ID decides the answer

[English](Lesson.md) · [简体中文](Lesson.CN.md) · [Course](../Course.md) · [Index](../README.md)

An operator wants the cache reset procedure. The query is “cache flush”. A migration preserves every word, every tenant and every permission. Afterwards the assistant cites a monitoring dashboard. A relevance dashboard reports perfect Recall@2 on this query. You have 100 minutes to reproduce the incident, identify the failing boundary and propose a release test.

## 1 · Freeze intent before reading code (10 min)

Assume this particular team uses flush to mean reset. That convention supplies a gold action for this exercise. It would be unsafe to infer permission to execute a reset from a search query. We will read documents only. Review [A01](../A01-Information-Retrieval.md) for term scoring and [F04](../../00-Foundations/04-AI-Evaluation/08-AB-Testing-and-Paired-Evaluation.md) for matched comparisons.

| Original ID | Tenant | Content |
|---|---|---|
| d1 | blue | cache reset restart worker |
| d2 | blue | disk alert rotate logs |
| d3 | red | cache reset private runbook |
| d4 | blue | cache metrics inspect dashboard |

Draw two copies of this table. In the second, exchange only the labels d1 and d4. Underline the sentence that should answer the operator in each copy. An evaluation keyed to d1 in both versions would reward the wrong sentence after migration. Keep a stable semantic label or carry the old-to-new ID mapping with the corpus snapshot.

## 2 · Reconstruct each list (20 min)

First apply the blue tenant filter. The red runbook must never participate in term counts or the evidence pack. The lexical branch scores distinct matching terms. Cache appears in two of the three visible records and flush in none. With one virtual matching row the weight of cache is 1+ln(4/3)≈1.288. Both candidate texts receive that weight. Ascending ID breaks the tie.

The rewritten branch substitutes reset for flush. Only the procedure gains 1+ln(4/2)≈1.693. Its total becomes 2.981. The dashboard remains at 1.288. The semantic preference is clear before fusion. Record the two lists by meaning, using R for reset and D for dashboard.

| Snapshot | Lexical | Rewritten |
|---|---|---|
| Original | R, D | R, D |
| Swapped | D, R | R, D |

## 3 · Find where information disappears (20 min)

A lexical score and a model score can use unrelated scales. Reciprocal rank fusion (RRF) replaces each score with a decreasing function of one-based rank. Let L be a list that contains document d, r its position and k a nonnegative smoothing constant. Missing documents contribute zero. The extra vote obtained by moving from second to first follows from a common denominator.
```math
S(d)=\sum_{L:d\in L}\frac{1}{k+r_L(d)},\qquad \Delta=\frac{1}{k+1}-\frac{1}{k+2}=\frac{1}{(k+1)(k+2)}
```

Before migration the reset procedure leads by twice that difference. At k=60 the lead is 2/3782≈0.000529. After migration both receive 1/61+1/62≈0.032522. This equality holds for every allowed k. The lexical branch turned equal scores into an ordered vote, and fusion discarded the rewrite branch's margin. The final ID tie-break now picks the dashboard.

Each passage costs four words and one ID. A five-slot pack retains only the winner. Recall@2 stays one because R is present. Reciprocal rank for R falls from 1 to 1/2 and top-one correctness falls from one to zero. A verifier can reread the wrong document perfectly. At which earlier boundary could you still repair the result?

## 4 · Build a counterexample, then a repair (30 min)

Write a test that compares returned text across snapshots. Make it fail against the existing [retrieve and pack](../../06-Projects/AgentForge/forge.py). Preserve both candidates until after reranking. In a separate function normalize the query aliases and count distinct query terms found in each candidate. If the best score is shared by different texts, abstain. Do not read outside the authorized candidates. Compare your solution with [ranking.py](ranking.py) only after predicting cache, cache dashboard and private.
```bash
cd 01-AI-Application-Engineering/studio
python3 -B ranking.py
python3 -B -m unittest -v
```

Observed on CPython 3.12.0 with the four records above. Each cell shows the original and swapped decisions. A dash means no answer. The [tests](test_ranking.py) preserve the failing legacy case as a regression witness and check that the fixture is restored.

| Query | Original policy | Coverage policy |
|---|---|---|
| cache flush | R → D | R → R |
| cache dashboard | D → D | D → D |
| cache | R → D | – → – |
| storage | logs → logs | logs → logs |
| private | – → – | – → – |

This intervention changes only labels. The rows are paired probes, not independent traffic samples. The coverage rule trades a guess on cache for two abstentions. If users routinely mean reset by cache, that choice could make service worse. Record ambiguous queries separately and test a clarification policy before adopting it.

## 5 · Transfer to a new incident (20 min)

Add a visible archived document containing cache reset obsolete instructions. The two best texts now share the same query terms. Design a version-aware rule, choose a trustworthy source for the validity interval and test a query made before the replacement date. Do not silently delete history to improve today's result.

Submit the four ranked lists, the hand calculation, one failing test and a release recommendation. In A03 carry both candidate IDs into the context budget experiment and hold ranking fixed. That separates assembly loss from ranking loss.

**Defense** · Could changing k fix this incident? If the two lexical ties shared an average rank, which document would win? What happens if you rerank after packing?

[Defense solutions](Solutions.md)
