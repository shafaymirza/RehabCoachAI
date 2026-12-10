"""End-to-end test: the same model and counter on skeletons that YOLO11m-pose found in the raw MM-Fit videos."""
import json, os, sys
os.environ["KPTS"] = "data/kout"                          # output of kaggle/extract
sys.path.insert(0, "src"); sys.path.insert(0, "tools")
import numpy as np, torch
import train_exercise as T, eval_reps as E
net = T.ExerciseTCN(); net.load_state_dict(torch.load("weights/exercise_tcn.pt")); out = {}
for s in ("test_seen", "test_unseen"):
    X, Y = T.load(s, 15); acc, f1, per, cm = T.evaluate(net, T.feats([T.centre(x) for x in X]), Y); ex = np.diag(cm)[1:].sum() / cm[1:].sum()
    R = E.run([s]); e = np.array([abs(r[2] - r[3]) for r in R])
    out[s] = dict(windows=len(Y), accuracy=acc, macro_f1=f1, exercise_accuracy=float(ex), per_class_f1=dict(zip(T.CLASSES, per)), sets=len(R), exact=float((e == 0).mean()), within_one=float((e <= 1).mean()), mae=float(e.mean()), labelled=sum(r[2] for r in R), counted=sum(r[3] for r in R))
    print(s, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out[s].items() if k != "per_class_f1"}, {c: round(float(v), 2) for c, v in zip(T.CLASSES, per)})
json.dump(out, open("data/yolo_metrics.json", "w"), indent=1)
