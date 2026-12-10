"""Train the squat fault model on the Squat Dataset (train photos) and score it on its separate test photos."""
import json, sys
import numpy as np
sys.path.insert(0, "src")
from rehabcoach.squat import posture
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

z = np.load("data/kpts/squat.npz"); X, y, tr = posture(z["k"]), z["y"], z["s"] == "train"
m = make_pipeline(StandardScaler(), LogisticRegression(C=.3, max_iter=2000, class_weight="balanced")).fit(X[tr], y[tr])
p, t = m.predict(X[~tr]), y[~tr]; sc, lr = m[0], m[1]
json.dump(dict(classes=list(lr.classes_), mean=sc.mean_.tolist(), scale=sc.scale_.tolist(), coef=lr.coef_.tolist(), intercept=lr.intercept_.tolist()), open("src/rehabcoach/squat_form.json", "w"))
r = dict(train=int(tr.sum()), test=int((~tr).sum()), accuracy=float((p == t).mean()), macro_f1=float(f1_score(t, p, average="macro")), classes=list(lr.classes_), confusion=confusion_matrix(t, p).tolist())
json.dump(r, open("data/squat_metrics.json", "w"), indent=1); print(r)
