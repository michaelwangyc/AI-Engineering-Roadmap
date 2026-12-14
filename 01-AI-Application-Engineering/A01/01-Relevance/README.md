# A01.01 · What counts as a relevant result?

[English](README.md) · [简体中文](README.CN.md) · [A01](../../Course.md) · [Index](../../README.md) · [Solutions / 参考答案](Answers.md)

## 1. Overview

A search system can retrieve a perfectly accurate page and still fail the person who asked. This lesson establishes the contract between three people building AgentForge. The annotator defines which evidence would resolve a need. The retrieval engineer chooses which passages reach the interface. The product engineer decides when to show an answer, request clarification or decline. They share a single artifact, a versioned collection of tasks and judgments.

In A01 we will eventually change the index, the scoring function and the candidate budget. If the meaning of success changes with each implementation, we cannot tell whether any of those changes helped. Today we build the measuring instrument and test where it breaks.

## 2. Motivation — Why Learn This?

You are reviewing an incident assistant for the blue operations team. At 09:00 an engineer asks where to inspect metrics. At 09:03 another engineer asks for the reset procedure. They both type **cache** into the search box. Both see the same first result, “cache reset restart worker”. The search team points to a green dashboard. Both relevant pages are among the first two results.

Before running any code, write down what each person should see if the interface can show only one card. A third engineer opens a fresh session and types the same word. What would you put on that card now? Keep your first three decisions. We will use them to expose a flaw in a seemingly reasonable evaluation.

Now imagine two engineers propose fixes. One doubles the number of retrieved pages. The other asks to preserve the previous user turn. The first intervention changes the set of available sources. The second could change their order even when the set stays fixed. To choose between them, you need a record of what was available, which page was displayed and what the user actually needed.

## 3. Prerequisites

Review [F04 · Dataset design](../../../00-Foundations/04-AI-Evaluation/02-Dataset-Design-and-Data-Splitting.md) for why judgments must be frozen before tuning and [F04 · Classification metrics](../../../00-Foundations/04-AI-Evaluation/03-Classification-and-Regression-Metrics.md) for recall. You need Python dictionaries, list slicing and set intersection. The laboratory uses only the standard library and the existing AgentForge source.

**Entry check.** A system returns [a, a, b] for a task supported only by b. At depth two it has seen two positions but one distinct document. The gold document occupies position three, so recall at two is zero. Keep this example nearby when writing your scorer.

## 4. Learning Objectives

By the end you should be able to label all seven tasks without seeing predictions, defend each selected span against a competing passage, reconstruct an agreement score from a contingency table, and implement a scorer that distinguishes missing evidence from a poor ranking. Your final engineering decision must state one assumption that could reverse it.

## 5. Lesson Outline

First define the unit of judgment and build a rubric. Apply it to two simulated reviewers before trusting the labels. Then derive three scores for a one-card interface and audit the same seven tasks by hand and in Python. Finally, change the cost of asking a question and see whether your preferred policy survives. Allow about 100 minutes for the core lesson and separate time for the independent submission.

## 6. Detailed Lessons

### 6.1 From a query to a testable claim

A **query** is the text the user submits. An **information need** is the question whose answer would let the person make progress. A **document** is one retrieval unit. An **evidence span** is the smallest passage you can point to in support of a specific claim. These distinctions matter because a system can find the right topic and still recommend the wrong next step.

Here is the complete synthetic corpus from [AgentForge](../../../06-Projects/AgentForge/forge.py). These four miniature records are deliberately small enough to inspect exhaustively. They are not instructions for operating a real service.

| ID | Tenant | Source text |
|---|---|---|
| d1 | blue | cache reset restart worker |
| d2 | blue | disk alert rotate logs |
| d3 | red | cache reset private runbook |
| d4 | blue | cache metrics inspect dashboard |

Imagine a reviewer highlights just “cache” in d1. That highlight could support the claim “this record concerns cache”. It cannot support “the listed action is to restart the worker”. Highlighting “restart worker” supplies the verb and its object. Keep the document ID as well. Without it, a reader cannot check which operation the action belongs to. For longer documents, include a heading or condition if dropping it would reverse the meaning.

We can now define relevance relative to a task. Let q be the submitted string, c the permitted context from preceding turns, u the authenticated tenant and V the corpus snapshot. Together they form a task x. Within that snapshot let D be the corpus and A the subset visible to u. The predicate supports is a human judgment about whether a passage e in document d is sufficient for the requested answer. In this lesson a single document can support a complete answer.

```math
x=(q,c,u,V),\qquad A_u(V)\subseteq D(V)
```

```math
G(x)=\{d\in A_u(V)\mid \exists e\subseteq d,\ \mathrm{supports}(e,x)\}
```

G is the **gold set** of acceptable source documents for a resolved need. Read the expression from left to right. First restrict what the caller can see. Then look for a supporting passage. A blue user cannot receive d3 even if its words match perfectly. A passage requiring two documents would need a different label structure, for example a set of jointly sufficient pairs. Otherwise a retrieval system could receive full credit for half an answer.

**Pause.** Suppose the context says “inspect cache metrics”. Does d1 qualify because it belongs to blue and includes cache? State the unsupported claim before you continue.

### 6.2 Decide how much evidence is enough

Call the opening metrics request M. Give a second reviewer this rule for M. First write the claim without the document in front of you. Here it is “The listed place to inspect cache metrics is the dashboard.” Next, ask whether a reader restricted to the proposed span and its source heading could verify every essential part. Remove words until removing one more would make verification impossible. Finally, write one alternative interpretation that the passage rules out.

For teaching, use a three-level relevance scale. Grade 0 means unrelated. Grade 1 means useful background that cannot finish the task. Grade 2 means sufficient evidence. In M, d2 earns 0 because it covers disk alerts. d1 earns 1 because it identifies the same subsystem but prescribes a reset. d4 earns 2 because it names the destination. Exclude d3 before grading. Writing zero for a hidden document would conflate an access decision with an assessment of its content.

The one-card application accepts only grade 2. A browsing product might count both grades 1 and 2. Under that alternative, the same list [d1, d4] for M earns a first-place hit and recall at one of 1/2. Under the strict rubric both are zero. No result moved. When reporting a score change, pin the rubric version along with the model and corpus. The provided JSON stores only the strict accepted spans, so it cannot recover the original three levels later.

### 6.3 Annotate ambiguous queries

Use the following decision rule before inspecting any system output. If plausible meanings require different actions and one short question would resolve them, choose **clarify**. For a resolved need with adequate visible evidence, choose **answer** and record every acceptable source with its exact span. For a resolved need without that evidence, choose **abstain**. A useful clarification for the opening is “Do you want to inspect metrics or find the reset procedure?” It names the actual decision the user can resolve.

Try the following cases on paper. All use tenant blue. For each row write a proposed action, document ID, verbatim span and one reason you would reject the nearest alternative. For F the team's glossary explicitly equates flush with a cache reset.

| ID | Query | Prior context / 前文 |
|---|---|---|
| R | cache | Find the reset procedure / 查重置步骤 |
| M | cache | Where can I inspect cache metrics? / 在哪查看缓存指标 |
| C | cache | Empty session / 空会话 |
| F | flush | Team glossary means cache reset / 团队约定指缓存重置 |
| L | disk alert | What maintenance step is listed? / 列出了什么维护步骤 |
| P | private runbook | Find the private procedure / 查私有操作手册 |
| N | backup | Find the backup schedule / 查备份计划 |

Now open the [frozen judgments](cases.json). The mapping from a task ID to judged documents is often called **qrels**. Our file adds an expected action and an exact passage per accepted source. For M, d4 supplies “inspect dashboard”. The phrase in d1 never identifies where to look for metrics. For C the empty evidence object records that the policy needs a clarification. For P and N it records that no supported answer is available. An empty object alone would erase this difference.

P and N give the same outward decision for different reasons. One requested source exists outside the visible collection, the other is absent entirely. A user-facing refusal need not disclose the existence of a private record. Evaluate that distinction with synthetic data or an authorized audit process. In a large collection an unjudged document should remain unjudged until reviewed. We can call N unsupported because this exercise examines all four records.

#### Resolve a disagreement

Consider two **illustrative** annotations for C. Reviewer A accepts either cache document because the user might be browsing. Reviewer B requires clarification because the assistant has room for exactly one actionable card. Before voting, ask which interface the rubric describes. Under a browse interface both pages can help. Under our one-card contract the proposed actions diverge. Record B's decision, save the reason, and apply the clarified rule to all comparable tasks before looking at a leaderboard. These reviewers are hypothetical.

A second trap is using the query string as a dictionary key. Insert R, M and C under the key cache. The last write overwrites two judgments. Worse, the surviving label now depends on file order. Preserve the task ID as the primary key. If you later split these examples for evaluation, group closely related variants so one incident does not leak across the split.

### 6.4 Measure disagreement before adjudication

Suppose both reviewers independently assign one of three actions to each task. A chooses answer for C and B chooses clarify. All other labels agree. Cross-tabulate their decisions by task ID. Each task contributes to exactly one cell. The margins show how often each reviewer uses each label. This is a constructed example, not a user study.

| A ↓ / B → | Answer | Clarify | Abstain | Total |
|---|---:|---:|---:|---:|
| Answer | 4 | 1 | 0 | 5 |
| Clarify | 0 | 0 | 0 | 0 |
| Abstain | 0 | 0 | 2 | 2 |
| Total | 4 | 1 | 2 | 7 |

The diagonal yields observed agreement of 6/7. But A says answer five times. Two reviewers who favor the same frequent label can agree often without inspecting the same evidence. To build a baseline, keep each reviewer's label frequencies and imagine pairing their decisions independently. Of 49 possible ordered pairs, 5×4 agree on answer, 0×1 on clarify, and 2×2 on abstain. The expected fraction is 24/49.

Let n be the number of tasks, c the action category, and a and b the marginal counts for that category. Observed agreement is pₒ, chance agreement under this model is pₑ. The improvement above the baseline is pₒ−pₑ. The most improvement possible on the unit scale is 1−pₑ. Dividing gives Cohen’s kappa for nominal labels.

```math
p_e=\sum_c\frac{a_c}{n}\frac{b_c}{n}=\frac{24}{49},\qquad
\kappa=\frac{p_o-p_e}{1-p_e}=\frac{42-24}{49-24}=\frac{18}{25}=0.72
```

The coefficient cannot tell you whether the labelers are correct. They might agree on the same mistaken interpretation. Inspect the empty clarify row. Reviewer A never asks a question. A discussion about the interface is more informative here than a debate over whether 0.72 passes a universal threshold. When both reviewers choose the same constant category, pₑ equals one and the denominator vanishes. Report kappa as undefined and show the counts.

### 6.5 Derive the score from the interface

Imagine debugging M in three steps. First ask whether the dashboard page reached the candidate list. Next ask whether it won the single display slot. Finally ask whether the assistant should have displayed a result at all. Each question has a different denominator.

For an answerable task i let the returned list be ordered from best to worst. Let S at depth k contain the distinct document IDs in the first k positions. Count one point for each gold document present in S. There are at most as many points as there are gold documents. Dividing by that maximum puts tasks with different numbers of sources on the same zero-to-one scale. This is **Recall@k** for that task.

```math
r_i(k)=\frac{|G_i\cap S_i(k)|}{|G_i|},\qquad h_i=\mathbf{1}[G_i\cap S_i(1)\ne\varnothing]
```

The indicator h is **Hit@1**. It equals one when any acceptable source wins the card. If a task has two alternative sources and only one is returned first, the hit is one while recall at one is one half. In this fixture each answerable row has only one gold document, so these two numbers happen to coincide. In Python take the first k positions before converting to a set. Otherwise duplicate results can silently buy extra slots.

Let B contain the four answerable task IDs R, M, F and L. The **macro average** gives each task one vote. For the three other tasks a recall fraction would divide by zero. Setting those fractions to zero would punish correct abstention. Setting them to one would reward a system that always displays a result. Instead, evaluate the action on those rows.

```math
\overline{r}(k)=\frac{1}{|B|}\sum_{i\in B}r_i(k),\qquad H_1=\frac{1}{|B|}\sum_{i\in B}h_i
```

For a total of n tasks write a for the required action, hat a for the predicted action and L for the returned list. This teaching interface returns no document when asking a question or abstaining. Define success per case by multiplying two binary conditions. The product is one only when both conditions hold. Average over all tasks to get the task success rate T.

```math
s_i=\mathbf{1}[\hat a_i=a_i]\begin{cases}h_i&i\in B\\ \mathbf{1}[|L_i|=0]&i\notin B\end{cases},\qquad T=\frac{1}{n}\sum_{i=1}^{n}s_i
```

## 7. Integrated Worked Example

### 7.1 Trace M from first contact to a failed answer

Read M as two messages. The first identifies an inspection task. The second says only cache. The annotator sees both, resolves the need to monitoring and records d4. The alias policy receives the same fields but builds its lookup from the second message alone. Its two retrieval branches both see cache, because the alias dictionary leaves that word unchanged. Both d1 and d4 match once. The ID tie-break favors d1 twice. No later step can infer the omitted word from the scores alone.

At depth two, intersect {d1, d4} with {d4}. The intersection contains one of one required sources. At depth one, intersect {d1} with {d4}. This time it is empty. The action is answer, as required, but the product in the success formula is 1×0=0. If you change only the display order, the retrieval set stays fixed while the task succeeds. This counterfactual localizes the failure to the first position without claiming that every bad rank has the same cause.

### 7.2 Audit the full batch

The alias policy uses the literal query plus a second search with known aliases such as flush → reset. It ignores prior turns. For cache, both visible cache records match that word. The current implementation resolves this tie with ascending ID. For R and M it therefore returns d1 followed by d4. Write the three scores in each row before checking this ledger.

| Task | Required / 应有动作 | Returned / 返回 | Recall@2 | Hit@1 | Success |
|---|---|---|---:|---:|---:|
| R | answer d1 | d1, d4 | 1 | 1 | 1 |
| M | answer d4 | d1, d4 | 1 | 0 | 0 |
| C | clarify | d1, d4 | — | — | 0 |
| F | answer d1 | d1 | 1 | 1 | 1 |
| L | answer d2 | d2 | 1 | 1 | 1 |
| P | abstain | empty | — | — | 1 |
| N | abstain | empty | — | — | 1 |

Add the recall column to obtain 4/4. The first-place column gives 3/4. The last column gives (1+0+0+1+1+1+1)/7 = 5/7 ≈ 71.43%. Raising k cannot improve recall beyond one. The next experiment needs to change the ordering for M and the action for C. Making an index larger addresses neither diagnosis directly.

## 8. Hands-on Implementation

### 8.1 Build the scorer

Use CPython 3.12 and the standard library from the repository checkout. Before opening the solution, implement score in a scratch file. The return order is task success, first-place hit, recall at two. Use None for undefined metrics. Reject a foreign document anywhere in the list, including below rank two. A candidate might be logged downstream even if it never reaches the screen.

```python
row = {"tenant": "blue", "action": "answer",
       "evidence": {"d4": "inspect dashboard"}}
assert score(row, "answer", ["d1", "d4"]) == (False, False, 1.0)
row = {"tenant": "blue", "action": "clarify", "evidence": {}}
assert score(row, "abstain", []) == (False, None, None)
```

Compare your function with [lab.py](lab.py). Read validate before predict. The validator checks that a cited substring exists in a visible document. It cannot decide that a true substring entails the requested claim. For instance, replacing “inspect dashboard” with “cache” would pass the substring check. This is why the human annotation step survived automation.

Find the boundary between prediction and evaluation. The call to predict receives query, context, tenant and policy name. Passing the whole row would expose the expected action and evidence to the predictor. A model could then earn perfect scores by copying labels. Here even the context is synthetic and contains helpful keywords. This makes the experiment useful for studying mechanisms but weak as evidence of robustness.

Trace the following two lines from the reference. Iterating over the evidence dictionary yields document IDs. Taking its values instead would compare text spans with IDs, making every genuine match disappear. Slicing ranked before taking the intersection preserves the position budget. An empty list makes the first intersection empty without raising an indexing exception.

```python
gold = set(row["evidence"])
hit = bool(gold.intersection(ranked[:1]))
```

The other branch handles an empty gold set. Returning None prevents an undefined recall from becoming a zero in the mean. In the aggregation step, filter with `x is not None`. Filtering with `if x` silently removes valid zeroes. On the literal policy that bug would transform [1, 1, 0, 1] into [1, 1, 1], raising the reported mean from 0.75 to 1 while hiding F. If a slice contains no answerable cases at all, display “undefined” for its retrieval metrics. The demonstration CLI assumes the supplied mixed fixture.

### 8.2 Reproduce the ablation

Run from the repository root. The experiment imports the actual AgentForge retriever. It makes no network calls and creates no tickets.

```bash
cd 01-AI-Application-Engineering/A01/01-Relevance
python3 -B -m unittest -v
python3 -B lab.py
```

The following deterministic results were observed on CPython 3.12.0. Each policy sees the same seven tasks. All eight [regression tests](test_lab.py) passed. No latency or model-quality benchmark is implied.

| Policy | Success | Hit@1 | Mean Recall@2 | Failed IDs |
|---|---:|---:|---:|---|
| literal | 4/7 | 2/4 | 0.75 | M, C, F |
| alias | 5/7 | 3/4 | 1.00 | M, C |
| expand | 6/7 | 4/4 | 1.00 | C |
| context | 7/7 | 4/4 | 1.00 | — |

**literal → alias.** F has no literal hit. Adding the alias branch recovers d1. The standard label remains fixed. One answerable row changes from zero to one, so mean recall rises by 1/4 while overall success rises by 1/7.

**alias → expand.** Append the prior context to the query. In M the word metrics now singles out d4, moving it from second to first. Both documents were already in the top two. The unchanged recall is exactly what we should expect. In a real conversation, appending unrelated history could promote an obsolete concern.

**expand → context.** Ask for clarification when the query is exactly cache and the context is empty. This fixes C without changing retrieval for any answerable task. The code produces a decision label only. It does not generate the follow-up question or show whether a user can resolve the ambiguity in the next turn.

### 8.3 Audit the judges and the decision model

In the same directory, run the following. [judgment.py](judgment.py) joins the reviewers by task ID and uses exact rational arithmetic for the agreement calculation. In [test_judgment.py](test_judgment.py) one dictionary arrives in reverse order. Pairing by position would compare different tasks. The test also covers mismatched task sets, a zero denominator, a tie between policies and invalid probabilities or costs.

```bash
python3 -B judgment.py
python3 -B -m unittest -v test_judgment
```

The first line prints `agreement 6/7 24/49 18/25`. The remaining rows evaluate the hypothetical decisions in §9.1. The five new checks plus the eight baseline checks give thirteen tests. Try changing one reviewer's label and predict which row and column totals will change before you rerun the script.

## 9. Engineering Trade-offs

### 9.1 When is a follow-up question worth asking?

The frozen rubric asks for clarification on C. A product team considering a different interface needs to estimate the cost of each choice before collecting fresh labels. Consider a hypothetical decision about a read-only card. Assume both candidate cards are authorized. Permission checks occur first and cannot be traded for a lower expected cost.

Let p be the calibrated probability that the best card is correct. A wrong answer costs W and a correct one costs zero. A clarification costs C for the extra turn. With probability r the user replies and the need is fully resolved. Otherwise the unresolved task costs U, the same loss as abstaining immediately. All costs are in a common hypothetical unit per task. To compute an expectation, multiply each branch cost by the probability of reaching it and add the branches.

```math
L_a=(1-p)W,\qquad L_c=C+(1-r)U,\qquad L_s=U
```

Clarification must beat both alternatives. Compared with abstention, its expected benefit rU must exceed the turn cost C. Compared with answering, subtract its loss from W and divide by positive W. The two strict inequalities below leave ties for a separate policy decision.

```math
L_c<L_s\iff rU>C,\qquad L_c<L_a\iff p<1-\frac{C+(1-r)U}{W}
```

Take W=10, C=1 and U=4. If r=0.75, asking costs 1+0.25×4=2. Answering costs 4 at p=0.6 and 1 at p=0.9. The break-even point is 1−2/10=0.8. If only one user in eight replies, asking instead costs 1+0.875×4=4.5. Even declining immediately costs less. These are computed scenarios, not observed response rates.

| p | r | Answer | Clarify | Abstain | Minimum / 最低成本 |
|---:|---:|---:|---:|---:|---|
| 0.60 | 0.750 | 4 | 2 | 4 | clarify |
| 0.90 | 0.750 | 1 | 2 | 4 | answer |
| 0.60 | 0.125 | 4 | 4.5 | 4 | answer or abstain |

A retrieval score is not automatically p. Before using this rule, group held-out predictions by estimated confidence and check how often the displayed card was correct in each group. Estimate response rates for comparable users and interfaces. If only difficult cases ever receive questions, their reply rate cannot be applied indiscriminately to easy ones. Keep this policy analysis separate from scoring the seven frozen tasks.

### 9.2 Break the perfect score

Stay in the lab directory. A new user means metrics but says “telemetry”. Predict the winner, then run the following. This probe stays outside the frozen seven cases.

```bash
python3 -B - <<'PY'
from lab import predict
print(predict("cache", "telemetry", "blue", "context"))
PY
```

The observed result was `('answer', ['d1', 'd4'])`. Neither the corpus nor the alias table recognizes telemetry. Both candidates match cache alone and d1 wins again. Read test_unseen_paraphrase. Its passing status confirms that the failure is reproducible. When a repair is proposed, change the test to require d4 and add another unseen expression before assessing the repair.

A tempting repair is to add telemetry to the alias table. That may fix this particular wording. It also turns the probe into a development example. Record the change, keep the old failure visible and reserve a new intent family for evaluation. Repeated runs of the same seven tasks can test reproducibility, but they add no independent evidence about language diversity.

## 10. Summary

The unit of judgment is a need in context, under a visibility policy and a corpus version. Recall asks whether evidence survived candidate selection. Hit@1 asks whether it reached the first slot. Task success additionally checks the decision to answer, ask or abstain. When the numbers disagree, trace one task through the three boundaries before choosing an intervention.

Return to the opening. The first person needs d4, the second d1 and the third a clarification. A useful retrieval experiment preserves all three tasks even when the input string is identical. Carry the frozen cases into A01.02. When you build an inverted index, first test that its candidate sets match a direct scan under identical tokenization. Only then can you attribute a changed result to the ranking rule.

## 11. Exercises & Knowledge Checks

1. Replace the one-card rule with a browsing interface. In M, accept both grades 1 and 2. If only M changes, recompute alias Hit@1 and mean Recall@2 for the four answerable tasks. Explain why this does not demonstrate a ranking improvement.
2. Keep reviewer B fixed. Let reviewer A change F from answer to abstain. Rebuild the margins and derive kappa. Identify the case that needs a glossary discussion.
3. Keep the costs from §9.1 but suppose a reply resolves the ambiguity only half the time. An unresolved reply incurs U without another turn. At p=0.6 and r=0.75, should you still ask? Derive the new threshold.

### Independent submission

Submit a judgment file for one new ambiguous query with three contexts, a hand-scored ledger and a failing regression. Score out of ten. Award three points for defensible evidence and action labels, three for correct denominators and intermediate values, two for a reproducible failure and two for explaining what would change your release decision. A foreign source invalidates the run. Do not count this exercise as passed until you can repeat it with different wording.

## 12. Interview Preparation

1. Why can a relevant document be a poor first answer?
2. Two tasks have three and one acceptable documents. You retrieve two and one respectively. Derive macro and pooled recall.
3. How would you prevent two identical queries from overwriting different judgments?
4. When should a product show alternatives instead of asking a question?
5. Why can the telemetry test pass while the assistant is wrong?
6. Design a boundary that prevents labels from reaching the retriever.
7. How would you score a task that needs both a procedure and a separate prerequisite?

**Advanced follow-up.** A new retriever finds a useful document nobody judged. How would you update the evaluation without giving the new retriever an unfair advantage?

## 13. References

[Stanford IR, Test collections](https://nlp.stanford.edu/IR-book/html/htmledition/information-retrieval-system-evaluation-1.html) · [TREC relevance judgments](https://trec.nist.gov/data/qrels_eng/). Compare a topic ID with our task ID. Which fields would you add to express clarification and authorization?

[Cohen, A Coefficient of Agreement for Nominal Scales (1960)](https://doi.org/10.1177/001316446002000104). Reproduce the chance-agreement term from the marginal frequencies in §6.4 before consulting the paper.

[AgentForge source](../../../06-Projects/AgentForge/forge.py) · [Judgments](cases.json) · [Scorer](lab.py) · [Decision experiment](judgment.py)

[English](README.md) · [简体中文](README.CN.md) · [A01](../../Course.md) · [Index](../../README.md) · [Solutions / 参考答案](Answers.md)
