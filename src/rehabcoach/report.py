"""Analysis view: the video on the left, a live dashboard on the right (reps, verdict, joint angle and form over time, rep table)."""
import cv2
import numpy as np

from . import draw
from .form import TITLES
from .reps import SPEC
from .window import put, B

H, PW = 720, 560                                     # canvas height, dashboard width
BG, CARD, GRID, GREY, DIM = (24, 20, 18), (34, 30, 27), (60, 54, 50), (170, 160, 150), (110, 100, 95)
GOOD, BAD = (90, 200, 90), (80, 80, 235)


class Report:
    def __init__(self, fps, total=None):
        self.fps, self.total = fps, total            # total frames, so the time axis is fixed for files
        self.angle, self.bad, self.name = [], [], None                # per frame: joint angle, 1 while the frame shows a fault

    def _axes(self, can, x, y, w, h, title, ylab, lo, hi, ticks):
        put(can, title, x + w // 2 - len(title) * 5, y - 10, .5, draw.WHITE, 1, B)
        for t in ticks:
            yy = int(y + h - (t - lo) / (hi - lo) * h)
            cv2.line(can, (x, yy), (x + w, yy), GRID, 1)
            put(can, ylab(t), x - 44, yy + 4, .38, GREY)
        span = (self.total or max(len(self.angle), 1)) / self.fps
        step = 5 if span <= 40 else 10
        for s in np.arange(0, span + 1e-6, step):
            xx = int(x + s / span * w)
            cv2.line(can, (xx, y), (xx, y + h), GRID, 1)
            put(can, f"{s:.0f}", xx - 5, y + h + 16, .38, GREY)
        put(can, "Time (s)", x + w // 2 - 28, y + h + 34, .4, GREY)
        cv2.rectangle(can, (x, y), (x + w, y + h), GRID, 1)

    def _x(self, i, x, w):
        n = self.total or max(len(self.angle), 2)
        return x + i / max(n - 1, 1) * w

    def render(self, img, k, s, frame, reps):
        """reps: [(Rep, RepReport), ...] finished so far."""
        h, w = img.shape[:2]
        vw = round(H * w / h)
        v = cv2.resize(img, (vw, H), interpolation=cv2.INTER_AREA)
        flagged = bool(getattr(s, "posture", "")) or (s.last is not None and frame - s.cue_frame < self.fps * 1.2 and bool(s.last.cues))
        if k is not None:
            q = k.copy()
            q[:, 0] *= vw / w
            q[:, 1] *= H / h
            draw.skeleton(v, q, draw.RED if flagged else draw.GREEN)
        self.angle.append(s.signal if s.exercise in SPEC else np.nan)
        self.bad.append(flagged)

        can = np.full((H, vw + PW, 3), BG, np.uint8)
        can[:, :vw] = v
        X = vw + 24
        on = s.exercise in SPEC
        self.name = s.exercise if on else self.name
        good = sum(not rr.cues for _, rr in reps)
        put(can, f"Reps: {len(reps)}", X, 44, 1.0, draw.WHITE, 2, B)
        put(can, TITLES[self.name] if self.name else "Looking...", X + 300, 44, .6, GREY)
        if reps:
            put(can, f"{good} good  /  {len(reps) - good} wrong", X + 300, 70, .5, GREY)
        if getattr(s, "posture", ""):
            put(can, f"Form: {s.posture.upper()}", X, 76, .65, BAD, 2, B)
        elif s.last is not None:
            put(can, "Form: " + (s.last.cues[0].upper() if s.last.cues else "GOOD"), X, 76, .65, BAD if s.last.cues else GOOD, 2, B)

        # joint angle over time, each finished rep shaded green or red
        ax, aw = X + 40, PW - 90
        t = np.array(self.angle, float)
        ok = np.isfinite(t)
        lo, hi = (np.nanmin(t) - 5, np.nanmax(t) + 5) if ok.sum() > 2 else (40, 180)
        lo, hi = 10 * np.floor(lo / 10), 10 * np.ceil(max(hi, lo + 40) / 10)
        y1, h1 = 120, 190
        name = SPEC[self.name][0].split("_")[0] if self.name else "joint"
        self._axes(can, ax, y1, aw, h1, f"{name.capitalize()} angle", lambda v: f"{v:.0f}", lo, hi, np.linspace(lo, hi, 4))
        for rep, rr in reps:
            a, b = int(self._x(rep.start, ax, aw)), int(self._x(rep.end, ax, aw))
            ov = can.copy()
            cv2.rectangle(ov, (a, y1 + 1), (b, y1 + h1 - 1), BAD if rr.cues else GOOD, -1)
            cv2.addWeighted(ov, .22, can, .78, 0, can)
        if ok.sum() > 2:
            xs = np.array([self._x(i, ax, aw) for i in range(len(t))])
            ys = y1 + h1 - (t - lo) / (hi - lo) * h1
            p = np.stack([xs, ys], 1)[ok].astype(np.int32)
            cv2.polylines(can, [p], False, (230, 170, 60), 2, cv2.LINE_AA)
            cv2.circle(can, tuple(int(c) for c in p[-1]), 4, draw.WHITE, -1, cv2.LINE_AA)

        # form score of each rep at the moment it finished
        y2, h2 = 392, 110
        self._axes(can, ax, y2, aw, h2, "Form score per rep", lambda v: f"{v:.0f}", 0, 100, (0, 50, 100))
        for rep, rr in reps:
            xx = int(self._x(rep.end, ax, aw))
            yy = int(y2 + h2 - rr.score / 100 * h2)
            cv2.line(can, (xx, y2 + h2), (xx, yy), BAD if rr.cues else GOOD, 6)

        # rep table, newest at the bottom
        y3 = 556
        for x, head in ((X, "REP"), (X + 70, "FORM"), (X + 300, "SCORE"), (X + 400, "TIME")):
            put(can, head, x, y3, .42, DIM)
        rows = reps[-6:]
        for j, (rep, rr) in enumerate(rows):
            yy = y3 + 24 + j * 24
            col = BAD if rr.cues else GOOD
            put(can, str(len(reps) - len(rows) + j + 1), X, yy, .5)
            put(can, rr.cues[0] if rr.cues else "Good", X + 70, yy, .5, col, 1)
            put(can, str(rr.score), X + 300, yy, .5)
            put(can, f"{rep.end / self.fps:.1f}s", X + 400, yy, .5)
        return can
