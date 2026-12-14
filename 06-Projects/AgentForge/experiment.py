import json
import math
import statistics
import sys
import time
from pathlib import Path
from forge import Forge, assist, retrieve
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"00-Foundations/04-AI-Evaluation"))
from cpu_lab import sign_p

CASES = [("reset","d1"),("disk","d2"),("metrics","d4"),("flush","d1"),
         ("storage","d2"),("purge","d1"),("cache dashboard","d4"),("unknown",None)]


def evaluate():
    a = Forge()
    pairs = []
    for hybrid in [False,True]:
        scores, gains, hits = [], [], []
        for q, gold in CASES:
            keys = retrieve(q,"blue",hybrid)
            result = a.run(q,hybrid=hybrid)
            scores.append(result.get("citation")==gold and result["status"]==("ok" if gold else "abstain"))
            if gold:
                hits.append(gold in keys[:2])
                gains.append(1/math.log2(keys.index(gold)+2) if gold in keys[:2] else 0)
        print("hybrid",hybrid,"success",sum(scores),len(scores),"recall@2",statistics.mean(hits),
              "ndcg@2",statistics.mean(gains))
        pairs.append(scores)
    print("paired p",sign_p(sum(b>a for a,b in zip(*pairs)),sum(b<a for a,b in zip(*pairs))))
    for budget in (4,5,10):
        print("budget",budget,sum(a.run(q,budget=budget).get("citation")==g for q,g in CASES if g))
    for steps in (1,2):
        for fault in ("before","after","down"):
            b = Forge()
            r = b.run("disk",skill="ticket",scopes=["read","write"],steps=steps,fault=fault)
            print(steps,fault,r["status"],b.db.execute("SELECT count(*) FROM tickets").fetchone()[0])
            b.db.close()
    for level in (127,128):
        print("image", level,a.run("",pixels=[level]*4)["status"])
    for conf in (.9,.6):
        print(json.dumps(assist(a,"flush",conf,4)))
    for i in range(110):
        if i == 10:
            samples = []
        start = time.perf_counter_ns()
        for q,_ in CASES:
            assist(a,q,.6,4)
        if i >= 10:
            samples.append((time.perf_counter_ns()-start)/1000)
    print("batch us",statistics.median(samples),sorted(samples)[94])
    a.db.close()


if __name__ == "__main__":
    evaluate()
