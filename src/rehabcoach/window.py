"""The app window: live video on top, what the coach sees and counts underneath."""
from collections import deque

import cv2
import numpy as np

from . import draw
from .form import TITLES
from .reps import SPEC

TITLE, W, PANEL = "RehabCoach AI", 1080, 150
BG, CARD, GREY = (26, 20, 16), (40, 32, 27), (165, 150, 140)
F, B = cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX


def put(img, txt, x, y, size, col=draw.WHITE, th=1, font=F):
    cv2.putText(img, txt, (int(x), int(y)), font, size, col, th, cv2.LINE_AA)
    return cv2.getTextSize(txt, font, size, th)[0][0]


class Window:
    def __init__(self):
        self.trace = deque(maxlen=160)
        self.name = None

    def render(self, img, k, s, frame, fps, live_fps):
        h, w = img.shape[:2]
        vh = min(round(W * h / w), 608)
        vw = min(W, round(vh * w / h))
        can = np.full((vh + PANEL, W, 3), BG, np.uint8)
        v, recent = cv2.resize(img, (vw, vh), interpolation=cv2.INTER_AREA), s.last is not None and frame - s.cue_frame < fps * 1.6
        bad = recent and bool(s.last.cues)
        live_bad = bool(getattr(s, 'posture', ''))
        if k is not None:
            q = k.copy()
            q[:, 0] *= vw / w
            q[:, 1] *= vh / h
            draw.skeleton(v, q, draw.RED if bad or live_bad else draw.GREEN)
        x0 = (W - vw) // 2
        can[:vh, x0:x0 + vw] = v
        if live_bad and not recent:
            txt = f"WRONG: {s.posture}"
            (tw, _), _ = cv2.getTextSize(txt, B, 1.2, 2)
            cv2.rectangle(can, ((W - tw) // 2 - 28, 18), ((W + tw) // 2 + 28, 82), draw.RED, -1)
            put(can, txt, (W - tw) // 2, 63, 1.2, draw.WHITE, 2, B)
            cv2.rectangle(can, (3, 3), (W - 4, vh - 4), draw.RED, 8)
        if recent:
            col = draw.RED if bad else (70, 150, 40)
            txt = f"WRONG: {s.cue}" if bad else "GOOD REP"
            (tw, _), _ = cv2.getTextSize(txt, B, 1.2, 2)
            cv2.rectangle(can, ((W - tw) // 2 - 28, 18), ((W + tw) // 2 + 28, 82), col, -1)
            put(can, txt, (W - tw) // 2, 63, 1.2, draw.WHITE, 2, B)
            if bad:
                cv2.rectangle(can, (3, 3), (W - 4, vh - 4), col, 8)

        y, on = vh, s.exercise in SPEC
        for a, b in ((12, 372), (384, 562), (574, W - 12)):
            cv2.rectangle(can, (a, y + 12), (b, y + PANEL - 12), CARD, -1)
        put(can, "EXERCISE", 28, y + 40, .5, GREY)
        put(can, TITLES[s.exercise] if on else "Looking...", 28, y + 80, 1.05, draw.WHITE if on else GREY, 2, B)
        live = s.live
        cv2.rectangle(can, (28, y + 104), (280, y + 114), (70, 58, 50), -1)
        cv2.rectangle(can, (28, y + 104), (28 + int(252 * live), y + 114), draw.GREEN if on else GREY, -1)
        put(can, f"{live:.0%}", 294, y + 115, .6)
        put(can, "REPS", 400, y + 40, .5, GREY)
        n = put(can, str(s.reps), 400, y + 116, 2.2, draw.GREEN, 4, B)
        put(can, f"{s.good} good", 414 + n, y + 92, .6, draw.GREEN)
        put(can, f"{s.reps - s.good} wrong", 414 + n, y + 116, .6, draw.RED if s.reps > s.good else GREY)
        put(can, f"{SPEC[s.exercise][0].split('_')[0].upper()} ANGLE" if on else "JOINT ANGLE", 590, y + 40, .5, GREY)
        put(can, f"{live_fps:.0f} FPS", 985, y + 40, .5, draw.GREEN)
        if s.exercise != self.name:
            self.name = s.exercise
            self.trace.clear()
        self.trace.append(s.signal if on else np.nan)
        t = np.array(self.trace, float)
        ok = np.isfinite(t)
        if ok.sum() > 2:
            lo, hi = t[ok].min(), max(t[ok].max(), t[ok].min() + 40)
            xs = 590 + np.arange(len(t)) * 380 / self.trace.maxlen
            ys = y + 124 - (t - lo) / (hi - lo) * 66
            p = np.stack([xs, ys], 1)[ok].astype(np.int32)
            cv2.polylines(can, [p], False, draw.GREEN, 2, cv2.LINE_AA)
            cv2.circle(can, tuple(int(a) for a in p[-1]), 5, draw.WHITE, -1, cv2.LINE_AA)
            put(can, f"{t[ok][-1]:.0f} deg", 985, y + 106, .6)
        return can
