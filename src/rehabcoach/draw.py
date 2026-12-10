"""Overlay drawing for the live app."""
import cv2
import numpy as np

from .form import TITLES
from .skeleton import BONES, MIN_CONF

GREEN, AMBER, RED, WHITE, DARK = (120, 222, 92), (60, 180, 255), (80, 80, 245), (255, 255, 255), (22, 18, 14)


def skeleton(img, k, color=GREEN):
    t = max(2, round(min(img.shape[:2]) / 240))
    for a, b in BONES:
        if k[a, 2] >= MIN_CONF and k[b, 2] >= MIN_CONF:
            cv2.line(img, tuple(int(v) for v in k[a, :2]), tuple(int(v) for v in k[b, :2]), color, t + 1, cv2.LINE_AA)
    for j in range(5, 17):
        if k[j, 2] >= MIN_CONF:
            cv2.circle(img, tuple(int(v) for v in k[j, :2]), t + 2, WHITE, -1, cv2.LINE_AA)


def hud(img, s, frame, fps):
    """Exercise, rep count, last rep's score and the cue."""
    h, w = img.shape[:2]
    u = min(h, w) / 720
    f = cv2.FONT_HERSHEY_DUPLEX

    def put(txt, x, y, size, col, th=1):
        cv2.putText(img, txt, (int(x * u), int(y * u)), f, size * u, col, max(1, round(th * u)), cv2.LINE_AA)

    x2, y2 = int(330 * u), int(170 * u)
    img[:y2, :x2] = (img[:y2, :x2] * .25 + np.array(DARK) * .75).astype(np.uint8)
    put(TITLES.get(s.exercise, s.exercise), 20, 42, .95, WHITE, 2)
    put(str(s.reps), 20, 142, 3, GREEN, 4)
    put("reps", 150, 112, .7, WHITE)
    put(f"{s.good} good", 150, 142, .7, GREEN)
    if s.last is not None and frame - s.cue_frame < fps * 2:
        col = GREEN if not s.last.cues else AMBER
        txt = f"{s.cue}   {s.last.score}"
        (tw, th), _ = cv2.getTextSize(txt, f, 1.2 * u, 2)
        x, y = (w - tw) // 2, h - int(40 * u)
        img[y - th - int(16 * u):y + int(18 * u), max(0, x - int(20 * u)):x + tw + int(20 * u)] = DARK
        cv2.putText(img, txt, (x, y), f, 1.2 * u, col, 2, cv2.LINE_AA)
