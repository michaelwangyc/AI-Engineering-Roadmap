"""Compare fixed and observation-dependent policies on the frozen fixture."""
import statistics
import time
from experiment import CASES
from forge import Forge, assist, pack, retrieve


def execute(a, q, mode):
    if mode == "adaptive":
        first = assist(a,q,.9,4)
        if first["status"] == "ok":
            return first, 1
        return assist(a,q,.6,4), 5
    return (assist(a,q,.9,4),1) if mode == "fast" else (assist(a,q,.6,4),4)


def compare(mode):
    a = Forge()
    successes = calls = credits = cites = correct = 0
    times = []
    for i in range(110):
        for q,gold in CASES:
            start = time.perf_counter_ns()
            r,c = execute(a,q,mode)
            elapsed = time.perf_counter_ns()-start
            if i >= 10:
                times.append(elapsed/1000)
            if i:
                continue
            credits += c
            if r["status"] == "ok":
                calls += r["trace"].count("verified")
                cites += 1
                correct += int(r["citation"] == gold)
                successes += int(r["citation"] == gold)
            else:
                successes += int(gold is None and r["status"]=="abstain")
    a.db.close()
    return (mode,successes,correct,cites,calls,credits,round(credits/successes,3),
            round(statistics.median(times),3),round(sorted(times)[759],3))


def probes():
    a = Forge()
    for i,(q,gold) in enumerate(CASES[:-1]):
        assert pack(retrieve(q,"blue"),5)[0] == gold
        for doc in ("d1","d2","d3","d4"):
            r = a.run(q,proposal={"doc":doc},skill="ticket",scopes=["read","write"],
                      request=str(i))
            assert r["status"] == ("ok" if doc == gold else "denied")
    print("authorized writes",a.db.execute("select count(*) from tickets").fetchone()[0])
    a.db.close()


if __name__ == "__main__":
    for mode in ("fast","review","adaptive"):
        print(*compare(mode))
    probes()
