# A01.01 · What counts as a relevant result?

[English](README.md) · [简体中文](README.CN.md) · [A01](../../Course.md) · [Index](../../README.md) · [Solutions / 参考答案](Answers.md)
## Opening incident · 10 minutes

You are reviewing an incident assistant for the blue operations team. At 09:00 an engineer asks where to inspect metrics. At 09:03 another engineer asks for the reset procedure. They both type **cache** into the search box. Both see the same first result, “cache reset restart worker”. The search team points to a green dashboard. Both relevant pages are among the first two results.

Before running any code, write down what each person should see if the interface can show only one card. A third engineer opens a fresh session and types the same word. What would you put on that card now? Keep your first three decisions. We will use them to expose a flaw in a seemingly reasonable evaluation.

This is the first Application lesson. In 100 minutes you will turn a conversation into a testable retrieval task, label evidence without seeing a ranking, derive three measures and debug a counterexample. You need Python sets and the distinction between a training example and a test case from [F04 02](../../../00-Foundations/04-AI-Evaluation/02-Dataset-Design-and-Data-Splitting.md). No vector database is required.

## 1 · Choose the unit of judgment · 15 minutes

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
G(x)=\{d\in A_u(V)\mid \exists e\subseteq d,\ \operatorname{supports}(e,x)\}
```

G is the **gold set** of acceptable source documents for a resolved need. Read the expression from left to right. First restrict what the caller can see. Then look for a supporting passage. A blue user cannot receive d3 even if its words match perfectly. A passage requiring two documents would need a different label structure, for example a set of jointly sufficient pairs. Otherwise a retrieval system could receive full credit for half an answer.

**Pause.** Suppose the context says “inspect cache metrics”. Does d1 qualify because it belongs to blue and includes cache? State the unsupported claim before you continue.

## 2 · Run a labeling session · 20 minutes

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

### Resolve a genuine disagreement

Consider two **illustrative** annotations for C. Reviewer A accepts either cache document because the user might be browsing. Reviewer B requires clarification because the assistant has room for exactly one actionable card. Before voting, ask which interface the rubric describes. Under a browse interface both pages can help. Under our one-card contract the proposed actions diverge. Record B's decision, save the reason, and apply the clarified rule to all comparable tasks before looking at a leaderboard. These reviewers are hypothetical.

A second trap is using the query string as a dictionary key. Insert R, M and C under the key cache. The last write overwrites two judgments. Worse, the surviving label now depends on file order. Preserve the task ID as the primary key. If you later split these examples for evaluation, group closely related variants so one incident does not leak across the split.

## 3 · Derive the score from the interface · 20 minutes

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

### Work the alias policy by hand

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

## 4 · Implement, then change one decision at a time · 25 minutes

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

## 5 · Break the perfect score · 10 minutes

Stay in the lab directory. A new user means metrics but says “telemetry”. Predict the winner, then run the following. This probe stays outside the frozen seven cases.

```bash
python3 -B - <<'PY'
from lab import predict
print(predict("cache", "telemetry", "blue", "context"))
PY
```

The observed result was `('answer', ['d1', 'd4'])`. Neither the corpus nor the alias table recognizes telemetry. Both candidates match cache alone and d1 wins again. Read test_unseen_paraphrase. Its passing status confirms that the failure is reproducible. When a repair is proposed, change the test to require d4 and add another unseen expression before assessing the repair.

Return to the opening. The first person needs d4, the second d1 and the third a clarification. A useful retrieval experiment preserves all three tasks even when the input string is identical. Carry the frozen cases into A01.02. When you build an inverted index, first test that its candidate sets match a direct scan under identical tokenization. Only then can you attribute a changed result to the ranking rule.

## Independent submission and English defense

Submit a judgment file for one new ambiguous query with three contexts, a hand-scored ledger and a failing regression. Score out of ten. Award three points for defensible evidence and action labels, three for correct denominators and intermediate values, two for a reproducible failure and two for explaining what would change your release decision. A foreign source invalidates the run. Do not count this exercise as passed until you can repeat it with different wording.

1. Why can a relevant document be a poor first answer?
2. Two tasks have three and one acceptable documents. You retrieve two and one respectively. Derive macro and pooled recall.
3. How would you prevent two identical queries from overwriting different judgments?
4. When should a product show alternatives instead of asking a question?
5. Why can the telemetry test pass while the assistant is wrong?
6. Design a boundary that prevents labels from reaching the retriever.
7. How would you score a task that needs both a procedure and a separate prerequisite?

## Further reading

[Stanford IR, Test collections](https://nlp.stanford.edu/IR-book/html/htmledition/information-retrieval-system-evaluation-1.html) · [TREC relevance judgments](https://trec.nist.gov/data/qrels_eng/). Compare a topic ID with our task ID. Which fields would you add to express clarification and authorization?

[English](README.md) · [简体中文](README.CN.md) · [A01](../../Course.md) · [Index](../../README.md) · [Solutions / 参考答案](Answers.md)
