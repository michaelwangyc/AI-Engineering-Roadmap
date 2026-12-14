# A01.01 · Solutions and grading notes

[English](Answers.md) · [简体中文](Answers.CN.md) · [A01](../../Course.md) · [Index](../../README.md) · [Lesson / 课文](README.md)

## Exercises

1. M now accepts d1 as well as d4. Both are in the first two, so recall remains 4/4 across tasks. The top document now counts as correct, moving Hit@1 from 3/4 to 4/4. The evaluation target changed. Rejudge both systems under the same rubric before comparing them.

2. A has counts (4,0,3), B has (4,1,2). Disagreements are C and F. Observed agreement is 5/7, expected agreement is (4×4+0×1+3×2)/49=22/49. Kappa is (35−22)/(49−22)=13/27≈0.4815. Resolve whether flush has a documented team meaning in F before revisiting C's interface ambiguity.

3. The probability of resolution is 0.75×0.5=0.375. Asking costs 1+0.625×4=3.5. Answering and declining each cost 4, so asking still wins. The new confidence threshold is 1−3.5/10=0.65. At p=0.7 the original and revised models choose different actions.

## Advanced follow-up

Pool previously unjudged candidates from all compared systems at the same depth. Hide system identity and ranking before review. Retain the original labels for reproducibility, publish a new judgment version and rescore every system on it. Report the remaining unjudged fraction. Any examples used to tune a system belong in development data.

## A worked submission

Use the same query “status” three times. A previous turn asks where to inspect cache metrics, a second asks for the disk alert maintenance step, and the third has no previous turn. Give each its own ID. Use blue throughout. The first two labels follow from explicit needs even though status occurs nowhere in the corpus. The third requires a follow-up because the two actions lead to different places.

```json
[
  {"id":"S1","query":"status","tenant":"blue","context":"cache metrics","action":"answer","evidence":{"d4":"inspect dashboard"}},
  {"id":"S2","query":"status","tenant":"blue","context":"disk alert","action":"answer","evidence":{"d2":"rotate logs"}},
  {"id":"S3","query":"status","tenant":"blue","context":"","action":"clarify","evidence":{}}
]
```

With the context policy, the first two rows both score (True, True, 1.0). S3 scores (False, None, None). The rule checks only the literal string cache. The system abstains on status, giving 2/3 success with 2/2 first hits. A failing assertion is shown below. A blanket clarification on every empty query would also change N. Freeze that control before modifying the policy.

```python
from lab import predict
assert predict("status", "", "blue", "context") == ("clarify", [])
```

## Interview solutions

1. A topic match can omit the evidence needed for the next decision. In M the reset page mentions cache but gives no location for monitoring. A single card must support the requested action.

2. Macro recall gives each task equal weight, (2/3 + 1)/2 = 5/6. Pooled recall gives each gold occurrence equal weight, (2+1)/(3+1) = 3/4. The less successful task has three times the weight of the other under pooling.

3. Key by a versioned task ID. Retain the exact query, allowed context, tenant and corpus revision. Reject duplicate IDs before collecting predictions. Group related cases when splitting.

4. A reversible browsing task with cheap comparison can benefit from showing alternatives. A single actionable suggestion with expensive mistakes favors clarification. Compare successful completions, extra turns and incorrect actions on the same intents.

5. The test asserts current behavior to document a bug. A release gate instead needs an independent expected document and a second paraphrase reserved before tuning. Count reproductions and fixed regressions separately.

6. Have a runner send only authorized input fields to a predictor. Store judgments separately and join predictions by ID in the scorer. The local function signature helps code review but a shared Python process cannot enforce secrecy against a predictor that reads the file.

7. Store sets of jointly sufficient evidence. A task passes the evidence check if at least one entire set is contained in the returned candidates. For required d1 and d4, returning d1 alone earns half the document recall and zero complete-evidence credit. A one-card interface may need a composite card or escalation.

[English](Answers.md) · [简体中文](Answers.CN.md) · [A01](../../Course.md) · [Index](../../README.md) · [Lesson / 课文](README.md)
