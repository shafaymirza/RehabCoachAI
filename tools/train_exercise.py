"""Train the exercise recogniser on MM-Fit skeletons. Splits are by session, as in the MM-Fit paper.

MM-Fit was filmed by one fixed camera, so a model trained on its 2D poses alone fails on other camera angles.
Half of the training windows are therefore made from the 3D poses, seen by a virtual camera at a random angle.
"""
import json, os, sys, time
from pathlib import Path
import numpy as np, torch
from torch import nn
sys.path.insert(0, "src")
from rehabcoach.model import CLASSES, WIN, ExerciseTCN
from rehabcoach.skeleton import FLIP, features

SPLIT = dict(train="01 02 03 04 06 07 08 16 17 18".split(), val="14 15 19".split(),
             test_seen="09 10 11".split(), test_unseen="00 05 12 13 20".split())
KPTS = os.environ.get("KPTS", "data/kpts")
LABELS, SRC = json.load(open("data/mmfit_labels.json")), 60            # 4 s of 15 fps frames, re-timed to 45
rng = np.random.default_rng(0); torch.manual_seed(0)


def windows(w, step):
    z = np.load(f"{KPTS}/w{w}.npz"); idx = (z["idx"] // 2).astype(int)
    k = z["kp"].copy(); k[..., 0] *= z["W"]; k[..., 1] *= z["H"]
    n = idx.max() + 2; K = np.zeros((n, 17, 3), np.float32); K[idx] = k
    have = np.zeros(n, bool); have[idx] = True; y = np.zeros(n, int); near = np.zeros(n, bool)
    for a, b, _, name in LABELS[f"w{w}"]:
        y[a // 2:b // 2] = CLASSES.index(name); near[max(0, a // 2 - 45):b // 2 + 45] = True
    X, Y = [], []
    for s in range(0, n - SRC, step):
        e = s + SRC; m = slice(s + 8, e - 8)
        if have[s:e].mean() < .9: continue
        c = np.bincount(y[m], minlength=11); lab = int(c.argmax())
        if c[lab] < .9 * (SRC - 16) or (lab == 0 and near[s:e].any()): continue
        X.append(K[s:e]); Y.append(lab)
    return X, Y


H36M = [9, 9, 9, 9, 9, 11, 14, 12, 15, 13, 16, 4, 1, 5, 2, 6, 3]        # Human3.6M index of each COCO joint


def windows3d(w, step):
    a = np.load(f"data/raw/mmfit/w{w}_pose_3d.npy"); fr = a[0, :, 0].astype(int); n = fr.max() // 2 + 2
    K = np.zeros((n, 17, 3), np.float32); have = np.zeros(n, bool); y = np.zeros(n, int); near = np.zeros(n, bool); m = fr % 2 == 0
    K[fr[m] // 2] = a[:, m][:, :, 1:].transpose(1, 2, 0)[:, H36M]; have[fr[m] // 2] = True
    for p, q, _, name in LABELS[f"w{w}"]:
        y[p // 2:q // 2] = CLASSES.index(name); near[max(0, p // 2 - 45):q // 2 + 45] = True
    X, Y = [], []
    for s in range(0, n - SRC, step):
        e = s + SRC; c = np.bincount(y[s + 8:e - 8], minlength=11); lab = int(c.argmax())
        if have[s:e].mean() < .9 or c[lab] < .9 * (SRC - 16) or (lab == 0 and near[s:e].any()): continue
        X.append(K[s:e]); Y.append(lab)
    return X, Y


def view(x3):
    """A virtual camera at a random angle looks at (T, 17, 3) joints in space -> (T, 17, 3) skeletons."""
    yaw, pitch = rng.uniform(0, 2 * np.pi), np.radians(rng.normal(0, 10))
    u = x3[..., 0] * np.cos(yaw) + x3[..., 1] * np.sin(yaw); d = -x3[..., 0] * np.sin(yaw) + x3[..., 1] * np.cos(yaw)
    v = -(x3[..., 2] * np.cos(pitch) + d * np.sin(pitch))
    z = 1 + d / rng.uniform(2500, 8000)                    # mild perspective
    return np.stack([u / z, v / z, np.ones_like(u)], -1).astype(np.float32)


def load(split, step):
    X, Y = [], []
    for w in SPLIT[split]:
        if Path(f"{KPTS}/w{w}.npz").exists():
            x, y = windows(w, step); X += x; Y += y
    return np.stack(X), np.array(Y)


def retime(x, lo, hi):                                     # x: (60,17,3) -> (45,17,3)
    n = rng.integers(lo, hi + 1); s = rng.integers(0, SRC - n + 1)
    return x[np.linspace(s, s + n - 1, WIN).round().astype(int)]


def augment(x):
    x = retime(x, 28, 60).copy()
    if rng.random() < .5: x = x[:, FLIP]; x[..., 0] *= -1
    c = x[..., :2].mean((0, 1)); p = x[..., :2] - c
    p[..., 0] *= rng.uniform(.7, 1.25)                    # a crude stand-in for other camera angles
    a = np.radians(rng.normal(0, 6)); p = p @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
    size = np.ptp(p[..., 1]) + 1
    x[..., :2] = p + np.cumsum(rng.normal(0, .0015 * size, p.shape), 0) * (rng.random() < .3) + rng.normal(0, .006 * size, p.shape)
    u = rng.random()
    if u < .15: x[:, [15, 16]] = 0                         # feet out of frame
    elif u < .35: x[:, 13:] = 0                            # legs out of frame
    elif u < .5: x[:, rng.choice([[7, 9], [8, 10], [13, 15], [14, 16], [7, 9, 13, 15], [8, 10, 14, 16]][rng.integers(6)], 2)] = 0
    return x


centre = lambda x: x[np.linspace(8, 52, WIN).round().astype(int)]
feats = lambda X: torch.tensor(np.stack([features(x) for x in X]))


def evaluate(net, X, Y):
    net.eval()
    with torch.no_grad(): p = torch.cat([net(b) for b in X.split(512)]).argmax(1).numpy()
    cm = np.zeros((11, 11), int); np.add.at(cm, (Y, p), 1)
    f1 = [2 * cm[i, i] / max(1, cm[i].sum() + cm[:, i].sum()) for i in range(11)]
    return float((p == Y).mean()), float(np.mean(f1)), f1, cm


if __name__ == "__main__":
    X2, Y2 = load("train", 6); X3, Y3 = map(list, ([], []))
    for w in SPLIT["train"]:
        x, y = windows3d(w, 6); X3 += x; Y3 += y
    X3, Y3 = np.stack(X3), np.array(Y3); ev = {s: load(s, 15) for s in ("val", "test_seen", "test_unseen")}
    V = [(x, y) for w in SPLIT["test_unseen"] for x, y in zip(*windows3d(w, 15))]           # unseen people from unseen angles
    ev["test_new_angles"] = (np.stack([view(x) for x, _ in V]), np.array([y for _, y in V])); del V
    print("train", X2.shape, np.bincount(Y2, minlength=11), X3.shape, {s: len(v[1]) for s, v in ev.items()}, flush=True)
    ev = {s: (feats([centre(x) for x in X]), Y) for s, (X, Y) in ev.items()}
    net, EP, BS, PER = ExerciseTCN(), int(sys.argv[1]) if len(sys.argv) > 1 else 16, 128, 1000
    steps = EP * (2 * (PER * 12) // BS + 2); opt = torch.optim.AdamW(net.parameters(), 1.5e-3, weight_decay=.02)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
    lossf, best, t0, hist = nn.CrossEntropyLoss(label_smoothing=.05), 0, time.time(), []
    pools = [[np.where(Y == c)[0] for c in range(11)] for Y in (Y2, Y3)]
    Path("weights").mkdir(exist_ok=True)
    for ep in range(EP):
        net.train(); tot = 0                               # every class equally often, "rest" twice as often
        o = [(src, t) for src in (0, 1) for c in range(11) for t in rng.choice(pools[src][c], PER * (2 if c == 0 else 1))]
        o = [o[i] for i in rng.permutation(len(o))]
        for s in range(0, len(o) - BS + 1, BS):
            b = o[s:s + BS]; loss = lossf(net(feats([augment(X2[t] if src == 0 else view(X3[t])) for src, t in b])), torch.tensor([(Y2, Y3)[src][t] for src, t in b]))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step(); tot += loss.item() * BS
        acc, f1, _, _ = evaluate(net, *ev["val"]); hist.append((tot / len(o), acc, f1)); torch.save(net.state_dict(), "weights/exercise_tcn.pt")
        print(f"{ep} loss {tot/len(o):.3f} val acc {acc:.4f} f1 {f1:.4f} {time.time()-t0:.0f}s", flush=True)
    res = {"history": hist, "params": sum(p.numel() for p in net.parameters()), "windows": {"train": len(Y2) + len(Y3)}}
    for s, (X, Y) in ev.items():
        acc, f1, per, cm = evaluate(net, X, Y); res[s] = dict(accuracy=acc, macro_f1=f1, per_class_f1=dict(zip(CLASSES, per)), confusion=cm.tolist()); res["windows"][s] = len(Y)
        res[s]["exercise_accuracy"] = float((np.diag(cm)[1:].sum()) / cm[1:].sum())
        print(s, f"acc {acc:.4f} f1 {f1:.4f} exercise-only {res[s]['exercise_accuracy']:.4f}", {c: round(float(v), 2) for c, v in zip(CLASSES, per)})
    json.dump(res, open("data/exercise_metrics.json", "w"), indent=1)
