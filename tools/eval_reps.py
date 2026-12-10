"""Rep counting on MM-Fit: compare the counter with the labelled reps of every set."""
import json, sys
import numpy as np
sys.path.insert(0, "src"); sys.path.insert(0, "tools")
from rehabcoach.reps import RepCounter, signal
from rehabcoach.skeleton import clean, joint_angles
from rehabcoach.coach import OneEuro
from rehabcoach.skeleton import MIN_CONF
from train_exercise import KPTS, LABELS, SPLIT
from pathlib import Path

def run(splits):
    rows = []
    for s in splits:
        for w in SPLIT[s]:
            p = Path(f"{KPTS}/w{w}.npz")
            if not p.exists(): continue
            z = np.load(p); idx = z["idx"]; k = z["kp"].copy(); k[..., 0] *= z["W"]; k[..., 1] *= z["H"]; fps = float(z["fps"]) / 2
            for a, b, reps, name in LABELS[f"w{w}"]:
                m = (idx >= a - 15) & (idx <= b + 15)
                if m.sum() < 20: continue
                f, c, kk = OneEuro(fps), RepCounter(name, fps), k[m].astype(float)
                kk[~(kk[..., 2] >= MIN_CONF)] = np.nan
                for i, x in enumerate(kk):
                    x = x.copy(); x[:, :2] = f(x[:, :2]); x[:, 2] = np.isfinite(x[:, 0]); c.update(i, float(signal(name, joint_angles(x[None]))[0]))
                c.finish(i)
                rows.append((s, name, reps, len(c.reps)))
    return rows

if __name__ == "__main__":
    R = run(SPLIT); out = {}
    def line(t, r):
        e = np.array([abs(x[2] - x[3]) for x in r]); d = dict(sets=len(e), exact=float((e == 0).mean()), within_one=float((e <= 1).mean()), mae=float(e.mean()), labelled=int(sum(x[2] for x in r)), counted=int(sum(x[3] for x in r)))
        out[t] = d; print(f"{t:28s}", {k: round(v, 3) if isinstance(v, float) else v for k, v in d.items()})
    for s in SPLIT: line(s, [x for x in R if x[0] == s] or [(s, "", 0, 0)])
    for n in sorted({x[1] for x in R}): line(n, [x for x in R if x[1] == n])
    json.dump(out, open("data/reps_metrics.json", "w"), indent=1)
