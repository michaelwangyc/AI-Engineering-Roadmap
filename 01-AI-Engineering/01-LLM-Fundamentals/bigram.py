"""A word-level causal language model with add-alpha smoothing."""

from collections import Counter, defaultdict
from math import exp, isfinite, log
from typing import Iterable, Sequence

BOS, EOS = "<BOS>", "<EOS>"


class BigramModel:
    def __init__(self, sentences: Iterable[str], alpha: float = 1.0) -> None:
        if not isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be positive and finite")
        self.alpha = alpha
        self.counts: dict[str, Counter[str]] = defaultdict(Counter)
        vocabulary = {EOS}
        for sentence in sentences:
            words = sentence.split()
            if BOS in words or EOS in words:
                raise ValueError("training text must omit boundary markers")
            vocabulary.update(words)
            for previous, following in zip([BOS, *words], [*words, EOS]):
                self.counts[previous][following] += 1
        self.vocabulary = tuple(sorted(vocabulary))

    def distribution(self, prefix: Sequence[str]) -> dict[str, float]:
        """Return next-token probabilities for a prefix of known words."""
        if any(token not in self.vocabulary or token == EOS for token in prefix):
            raise ValueError("prefix must contain known words only")
        previous = prefix[-1] if prefix else BOS
        counts = self.counts.get(previous, Counter())
        total = sum(counts.values())
        size = len(self.vocabulary)
        if total == 0:
            return dict.fromkeys(self.vocabulary, 1 / size)
        scale = max(1.0, self.alpha)
        denominator = total / scale + (self.alpha / scale) * size
        return {
            token: (counts[token] / scale + self.alpha / scale) / denominator
            for token in self.vocabulary
        }

    def log_probability(self, prompt: Sequence[str], continuation: Sequence[str]) -> float:
        """Score a nonempty continuation, optionally ending with EOS."""
        if not continuation or EOS in continuation[:-1]:
            raise ValueError("provide at least one target and place EOS last")
        prefix = list(prompt)
        score = 0.0
        for token in continuation:
            probabilities = self.distribution(prefix)
            if token not in probabilities:
                raise ValueError(f"unknown target: {token!r}")
            score += log(probabilities[token])
            prefix.append(token)
        return score

    def generate(self, prompt: Sequence[str], max_new_tokens: int) -> list[str]:
        """Return greedy continuation tokens, including EOS if selected."""
        if max_new_tokens < 0:
            raise ValueError("token limit must be nonnegative")
        prefix = list(prompt)
        generated: list[str] = []
        for _ in range(max_new_tokens):
            probabilities = self.distribution(prefix)
            token = max(probabilities, key=probabilities.__getitem__)
            generated.append(token)
            if token == EOS:
                break
            prefix.append(token)
        return generated


if __name__ == "__main__":
    model = BigramModel(["i like tea", "i like tea", "i like coffee"])
    prompt = ["i", "like"]
    target = ["tea", EOS]
    score = model.log_probability(prompt, target)
    print("Next-token probabilities:", model.distribution(prompt))
    print(f"Continuation probability: {exp(score):.6f}")
    print(f"Mean NLL: {-score / len(target):.6f} nats")
    print(f"Perplexity: {exp(-score / len(target)):.6f}")
    print("Greedy continuation:", " ".join(model.generate(prompt, 5)))
