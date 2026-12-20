"""Form rules. Every rule is a joint angle with a threshold, so the coach can always say why it complained."""
import warnings
from dataclasses import dataclass

import numpy as np

from .skeleton import LHIP, LSH, RHIP, RSH
from .squat import CUES, SquatForm

_squat = None

TITLES = {"squats": "Squat", "lunges": "Lunge", "pushups": "Push-up", "situps": "Sit-up", "bicep_curls": "Bicep curl",
          "tricep_extensions": "Tricep extension", "dumbbell_rows": "Dumbbell row",
          "dumbbell_shoulder_press": "Shoulder press", "lateral_shoulder_raises": "Lateral raise",
          "jumping_jacks": "Jumping jack", "rest": "Rest"}


@dataclass(frozen=True)
class Rule:
    metric: str      # joint angle name without the side
    how: str         # min / max over the rep
    op: str          # "<=" or ">="
    limit: float
    cue: str         # what to tell the user when it is broken
    cost: int        # points lost
    side_only: bool = False   # only meaningful when filmed from the side
    front_only: bool = False


RULES = {
    # From the front, a deep squat barely bends the knee on screen, so depth is how far the hips drop towards the knees.
    "squats": [Rule("knee", "min", "<=", 105, "Go lower", 30, side_only=True),
               Rule("drop", "min", "<=", 0.45, "Go lower", 30, front_only=True)],
    "lunges": [Rule("knee", "min", "<=", 115, "Drop the back knee", 30), Rule("lean", "max", "<=", 25, "Keep your torso upright", 25, True)],
    "pushups": [Rule("elbow", "min", "<=", 100, "Go lower", 30), Rule("line", "p20", ">=", 150, "Keep your hips in line", 30, True)],
    "situps": [Rule("hip", "min", "<=", 80, "Come all the way up", 30)],
    "bicep_curls": [Rule("elbow", "min", "<=", 75, "Curl higher", 25), Rule("elbow", "max", ">=", 130, "Straighten your arm", 25),
                    Rule("shoulder", "max", "<=", 50, "Keep your elbow still", 25, True)],
    "tricep_extensions": [Rule("elbow", "max", ">=", 145, "Straighten your arm", 30), Rule("elbow", "min", "<=", 85, "Bend more", 25)],
    "dumbbell_rows": [Rule("elbow", "min", "<=", 115, "Pull higher", 30)],
    "dumbbell_shoulder_press": [Rule("elbow", "max", ">=", 150, "Press all the way up", 30), Rule("elbow", "min", "<=", 100, "Lower further", 20)],
    "lateral_shoulder_raises": [Rule("shoulder", "max", ">=", 75, "Raise to shoulder height", 30), Rule("shoulder", "max", "<=", 115, "Stop at shoulder height", 20)],
    "jumping_jacks": [Rule("hands", "min", "<=", 1.9, "Hands together overhead", 25)],
}


@dataclass
class RepReport:
    score: int
    cues: list
    measured: dict


def side_view(k):
    """True when the shoulders look narrow next to the torso, i.e. the camera sees the person from the side."""
    p = k[..., :2]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sh = np.linalg.norm(p[:, LSH] - p[:, RSH], axis=-1)
        to = np.linalg.norm((p[:, LSH] + p[:, RSH] - p[:, LHIP] - p[:, RHIP]) / 2, axis=-1)
        r = np.nanmedian(sh / np.maximum(to, 1))
    return not np.isfinite(r) or r < 0.6


def _reduce(x, how):
    x = x[np.isfinite(x)]
    if not len(x):
        return np.nan
    return {"min": np.min, "max": np.max, "p20": lambda a: np.percentile(a, 20)}[how](x)


def _extra(k):
    """Measures that are not joint angles. drop: 1 standing, 0 thighs level. hands: gap between raised hands, in shoulder widths."""
    p = np.where(k[..., 2:] > 0, k[..., :2], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        y = [np.nanmean(p[:, i, 1], axis=1) for i in ([11, 12], [13, 14], [15, 16])]
        drop = (y[1] - y[0]) / np.maximum(y[2] - y[1], 1)
        up = np.maximum(p[:, 9, 1], p[:, 10, 1]) < np.nanmean(p[:, [5, 6], 1], axis=1)
        width = np.nanmedian(np.linalg.norm(p[:, LSH] - p[:, RSH], axis=-1))
        gap = np.where(up, np.abs(p[:, 9, 0] - p[:, 10, 0]) / max(width, 1), 9.0)
    return {"drop_l": drop, "drop_r": drop, "hands_l": gap, "hands_r": gap}


def report(name, ang, k):
    """Judge one rep. ang = joint_angles of the rep's frames, k = its (T, 17, 3) skeletons."""
    side, score, cues, measured = side_view(k), 100, [], {}
    ang = {**ang, **_extra(k)}
    for r in RULES.get(name, []):
        pair = [_reduce(ang[f"{r.metric}_{s}"], r.how) for s in "lr"]
        pair = [v for v in pair if np.isfinite(v)]
        if not pair or (r.side_only and not side) or (r.front_only and side):
            continue
        v = float(max(pair) if r.op == ">=" else min(pair))      # judge the better-seen, better-performing side
        measured[f"{r.metric} {r.how}"] = round(v, 2)
        if (v > r.limit) if r.op == "<=" else (v < r.limit):
            score -= r.cost
            cues.append(r.cue)
    if name == "squats" and side and not cues:                      # learned check, over the bottom of the squat
        global _squat
        _squat = _squat or SquatForm()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            knee = np.nanmin(np.stack([ang["knee_l"], ang["knee_r"]]), 0)
        if np.isfinite(knee).any():
            low = np.where(knee <= np.nanmin(knee) + 15)[0]
            seen = [j for j in low if np.isfinite(k[j, [5, 11, 13, 15], 0]).all() or np.isfinite(k[j, [6, 12, 14, 16], 0]).all()]
            votes = [_squat(np.nan_to_num(k[j])) for j in seen]
            bad = [p for f, p in votes if CUES.get(f)]
            if votes:
                measured["bad back share"] = round(len(bad) / len(votes), 2)
            if votes and len(bad) >= 0.5 * len(votes) and np.mean(bad) >= 0.7:
                score -= 25
                cues.append(CUES["bad back"])
    return RepReport(max(score, 0), cues, measured)


def live_posture(k, ang):
    """The squat fault seen in this one frame, or "" (only near the bottom, side view, whole side visible)."""
    global _squat
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        knee = np.nanmin([ang["knee_l"][0], ang["knee_r"][0]])
    if not np.isfinite(knee) or knee > 120 or not side_view(k[None]):
        return ""
    if not (np.isfinite(k[[5, 11, 13, 15], 0]).all() or np.isfinite(k[[6, 12, 14, 16], 0]).all()):
        return ""
    _squat = _squat or SquatForm()
    fault, p = _squat(np.nan_to_num(k))
    return CUES.get(fault) or "" if p >= 0.8 else ""
