"""rehabcoach video.mp4 | rehabcoach webcam"""
import argparse
import csv
import json
from pathlib import Path

import cv2

from . import draw
from .coach import Coach, Recogniser
from .form import TITLES
from .reps import SPEC

REPO = "https://github.com/shafaymirza/RehabCoachAI/releases/download/v1.0/"


def weights(path):
    p = Path(path)
    if not p.exists():
        import urllib.request
        p.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {p.name} ...")
        urllib.request.urlretrieve(REPO + p.name, p)
    return p


def main():
    ap = argparse.ArgumentParser(prog="rehabcoach", description="Counts reps and checks form from any camera.")
    ap.add_argument("source", help="a video file, or 'webcam'")
    ap.add_argument("--exercise", choices=list(SPEC), help="skip automatic recognition")
    ap.add_argument("--out", help="folder for the annotated video, reps.csv and summary.json")
    ap.add_argument("--pose", default="yolo11n-pose.pt", help="Ultralytics pose model (n is fastest, m is steadier)")
    ap.add_argument("--weights", default="weights/exercise_tcn.pt")
    ap.add_argument("--no-show", action="store_true", help="do not open a window")
    a = ap.parse_args()

    from ultralytics import YOLO
    pose, live = YOLO(a.pose), a.source == "webcam"
    cap = cv2.VideoCapture(0 if live else a.source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {a.source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    if live:                                   # measure what this machine can really do
        import time
        t = time.time()
        for _ in range(12):
            pose.predict(cap.read()[1], verbose=False)
        fps = min(fps, 11 / max(time.time() - t, .1))
        print(f"Running at about {fps:.0f} frames per second. Press q to stop.")
    rec = None if a.exercise else Recogniser(weights(a.weights))
    coach, out, i = Coach(fps, rec, a.exercise), None, 0
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        size = int(cap.get(3)), int(cap.get(4))
        out = cv2.VideoWriter(str(Path(a.out) / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    while True:
        ok, img = cap.read()
        if not ok:
            break
        r, k = pose.predict(img, verbose=False, conf=.35)[0], None
        if len(r.boxes):
            x = r.boxes.xyxy.cpu().numpy()
            k = r.keypoints.data[((x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])).argmax()].cpu().numpy()
        s = coach.update(k)
        if k is not None:
            bad = s.last is not None and s.last.cues and i - s.cue_frame < fps * 1.5
            draw.skeleton(img, k, draw.AMBER if bad else draw.GREEN)
        draw.hud(img, s, i, fps)
        if out:
            out.write(img)
        if not a.no_show:
            cv2.imshow("RehabCoachAI", img)
            if cv2.waitKey(1) & 255 == ord("q"):
                break
        i += 1
    cap.release()
    if out:
        out.release()
        with open(Path(a.out) / "reps.csv", "w", newline="", encoding="utf8") as f:
            w = csv.writer(f)
            w.writerow(["exercise", "rep", "score", "cues", "angles"])
            for name, n, r in coach.s.history:
                w.writerow([TITLES[name], n, r.score, "; ".join(r.cues), json.dumps(r.measured)])
    tot = {}
    for name, _, r in coach.s.history:
        d = tot.setdefault(TITLES[name], {"reps": 0, "good": 0, "scores": []})
        d["reps"] += 1
        d["good"] += not r.cues
        d["scores"].append(r.score)
    for d in tot.values():
        d["average_score"] = round(sum(d["scores"]) / len(d["scores"]))
    print(json.dumps(tot, indent=1))
    if a.out:
        Path(a.out, "summary.json").write_text(json.dumps(tot, indent=1))


if __name__ == "__main__":
    main()
