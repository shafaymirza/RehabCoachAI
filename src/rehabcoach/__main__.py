"""rehabcoach video.mp4 | rehabcoach webcam"""
import argparse
import csv
import json
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

from . import draw
from .coach import Coach, Recogniser
from .form import TITLES
from .reps import SPEC
from .window import TITLE, Window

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
    ap.add_argument("--imgsz", type=int, nargs="+", default=[640], help="pose input size, smaller is faster")
    ap.add_argument("--fast", action="store_true", help="faster pose model for laptops without a GPU (needs openvino)")
    ap.add_argument("--weights", default="weights/exercise_tcn.pt")
    ap.add_argument("--no-show", action="store_true", help="do not open a window")
    ap.add_argument("--report", action="store_true", help="analysis view: video plus live charts and a rep table (saved as report.mp4 with --out)")
    a = ap.parse_args()

    from ultralytics import YOLO
    if a.fast:
        a.pose, a.imgsz = "yolo11n-pose_openvino_model", [288, 512]
        if not Path(a.pose).exists():
            YOLO("yolo11n-pose.pt").export(format="openvino", imgsz=(288, 512))
    size_in = a.imgsz if len(a.imgsz) > 1 else a.imgsz[0]
    pose, live = YOLO(a.pose, task="pose"), a.source == "webcam"
    cap = cv2.VideoCapture(0 if live else a.source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {a.source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    if live:                                   # measure what this machine can really do
        t = time.time()
        for _ in range(12):
            pose.predict(cap.read()[1], verbose=False, imgsz=size_in)
        fps = min(fps, 11 / max(time.time() - t, .1))
        print(f"Running at about {fps:.0f} frames per second. Press q to stop.")
    rec = None if a.exercise else Recogniser(weights(a.weights))
    coach, out, i = Coach(fps, rec, a.exercise), None, 0
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        size = int(cap.get(3)), int(cap.get(4))
        out = cv2.VideoWriter(str(Path(a.out) / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    def look(img):
        r = pose.predict(img, verbose=False, conf=.35, imgsz=size_in)[0]
        if not len(r.boxes):
            return None
        x = r.boxes.xyxy.cpu().numpy()
        return r.keypoints.data[((x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])).argmax()].cpu().numpy()

    ok, img = cap.read()
    if ok:
        look(img)                                        # warm up
    pool, win, ticks, seen, name = ThreadPoolExecutor(1), Window(), deque(maxlen=30), 0, ""
    if a.report:
        from .report import Report
        win, done, rout = Report(fps, None if live else int(cap.get(cv2.CAP_PROP_FRAME_COUNT))), [], None
    print(f"{'camera' if live else Path(a.source).name}  {int(cap.get(3))}x{int(cap.get(4))}  pose model {Path(a.pose).stem}")
    t0 = time.time()
    while ok:
        job = pool.submit(look, img)
        nxt, upcoming = cap.read()
        k = job.result()
        s = coach.update(k)
        if s.exercise != name:
            name = s.exercise
            if name in SPEC:
                print(f"[{i / fps:5.1f}s] {TITLES[name]} detected ({s.live:.0%})", flush=True)
        for ex, n, r in s.history[seen:]:
            if a.report:
                done.append((coach.counter.reps[-1], r))
            print(f"[{i / fps:5.1f}s] {TITLES[ex]} rep {n}  {'WRONG: ' + ', '.join(r.cues) if r.cues else 'good'}", flush=True)
        seen = len(s.history)
        if not live and not a.no_show:                   # play files at their own speed
            time.sleep(max(0, t0 + i / fps - time.time()))
        ticks.append(time.time())
        if a.report:
            view = win.render(img, k, s, i, done)
            if a.out:
                if rout is None:
                    rout = cv2.VideoWriter(str(Path(a.out) / "report.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, view.shape[1::-1])
                rout.write(view)
        if not a.no_show:
            speed = (len(ticks) - 1) / max(ticks[-1] - ticks[0], .01)
            cv2.imshow(TITLE, view if a.report else win.render(img, k, s, i, fps, speed))
            if cv2.waitKey(1) & 255 == ord("q"):
                break
        if out:
            if k is not None:
                draw.skeleton(img, k)
            draw.hud(img, s, i, fps)
            out.write(img)
        ok, img, i = nxt, upcoming, i + 1
    pool.shutdown()
    print(f"Processed {i} frames at {i / max(time.time() - t0, .01):.0f} frames per second")
    cap.release()
    if a.report and rout is not None:
        rout.release()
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
    print("\nSession summary")
    for ex, d in tot.items():
        print(f"  {ex:<16} {d['reps']:>3} reps   {d['good']:>3} good  {d['reps'] - d['good']:>3} wrong")
    if a.out:
        Path(a.out, "summary.json").write_text(json.dumps(tot, indent=1))


if __name__ == "__main__":
    main()
