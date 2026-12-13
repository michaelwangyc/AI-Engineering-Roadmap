# Interview answers

## Lesson 01

[Evaluation Fundamentals](01-Evaluation-Fundamentals.md)

Use weights representing the target population and report strata separately. Rare critical failures may require a separate gate.

**Exercise answer.** The change is .1(.50−.95)=−.045, giving .815.

## Lesson 02

[Dataset Design and Data Splitting](02-Dataset-Design-and-Data-Splitting.md)

Yes. Near duplicates and future-derived features can remain. Audit lineage, timestamps and group IDs before fitting preprocessing.

**Exercise answer.** A chronological split within users targets this question if features respect event availability. A group holdout answers a different deployment question.

## Lesson 03

[Classification and Regression Metrics](03-Classification-and-Regression-Metrics.md)

The F1 denominator is zero. Disclose the undefined convention and slice count so a macro average is interpretable.

**Exercise answer.** MAE and RMSE double; MSE quadruples because the square is applied before averaging.

## Lesson 04

[Language Model Evaluation](04-Language-Model-Evaluation.md)

The event unit and denominator change. Use identical text and a common normalization such as log likelihood per byte with compatible boundary conventions.

**Exercise answer.** Its log loss adds zero while increasing the denominator. Positive mean loss falls and reported perplexity improves spuriously.

## Lesson 05

[Task Success Metrics](05-Task-Success-Metrics.md)

Keep a joint success flag and independent reason flags. Overlapping causes must be handled explicitly when totaling failures.

**Exercise answer.** For task success it is one task; for attempt reliability it is all attempts. Publish both definitions with costs.

## Lesson 06

[Statistical Significance](06-Statistical-Significance.md)

It measures incompatibility with the specified null. Report effect size, uncertainty and a practical threshold independently.

**Exercise answer.** Two of 64 patterns are at least as extreme, yielding .03125 under exchangeability and independence.

## Lesson 07

[Confidence Intervals](07-Confidence-Intervals.md)

Independence may fail. Use independent users as sampling units or a suitable cluster-based procedure.

**Exercise answer.** Solving n/(n+3.8416)>.95 gives n>72.99, so 73 trials suffice.

## Lesson 08

[AB Testing and Paired Evaluation](08-AB-Testing-and-Paired-Evaluation.md)

Retain timed-out pairs and apply the prespecified outcome rule. Dropping them conditions on completion and changes the estimand.

**Exercise answer.** Yes. Shared queue capacity or interacting users can couple outcomes across groups. Define isolation or account for cluster-level assignment.

## Lesson 09

[Benchmark Design](09-Benchmark-Design.md)

Validate input lengths, arrivals, cache state and retry behavior against a target workload. Report conditions under which the comparison holds.

**Exercise answer.** Generally no. Quantiles depend on ranks across pooled samples, so merge raw observations or appropriately weighted distributions.

## Lesson 10

[Latency Throughput and Cost](10-Latency-Throughput-and-Cost.md)

Waiting for batch formation can violate latency deadlines. Measure completion and deadline satisfaction under the same offered load.

**Exercise answer.** State zero successes and the total spend; the finite ratio is undefined. Never report zero cost per success.

## Lesson 11

[Error Analysis and Regression Testing](11-Error-Analysis-and-Regression-Testing.md)

Repeated fixes adapt to known cases. A separate sample estimates generalization to unseen cases and failure variants.

**Exercise answer.** Apply a prespecified critical-slice gate. Net counts weight all tasks equally and may mask unacceptable impact.

## Lesson 12

[Reproducibility](12-Reproducibility.md)

Kernel order, library versions, concurrency and external services can vary. Record the environment and use tolerances appropriate to the metric.

**Exercise answer.** Rescore both saved outputs using one frozen scorer. Aligned IDs remove task-mix differences but do not control scoring drift.

## Lesson 13

[Evaluation Project and Interview](13-Evaluation-Project-and-Interview.md)

Inspect paired failures, uncertainty, cost and critical slices. Decide against prespecified gates and retain traces for rollback diagnosis.

**Exercise answer.** Show paired quality effects, qualified success, deadline misses and their slices, with workload and uncertainty. Record the failed gate explicitly.
