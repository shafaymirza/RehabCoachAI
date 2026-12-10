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


RULES = {
    "squats": [Rule("knee", "min", "<=", 105, "Go lower", 30)],
    "lunges": [Rule("knee", "min", "<=", 115, "Drop the back knee", 30), Rule("lean", "max", "<=", 25, "Keep your torso upright", 25, True)],
    "pushups": [Rule("elbow", "min", "<=", 100, "Go lower", 30), Rule("line", "p20", ">=", 150, "Keep your hips in line", 30, True)],
    "situps": [Rule("hip", "min", "<=", 80, "Come all the way up", 30)],
    "bicep_curls": [Rule("elbow", "min", "<=", 75, "Curl higher", 25), Rule("elbow", "max", ">=", 130, "Straighten your arm", 25),
                    Rule("shoulder", "max", "<=", 50, "Keep your elbow still", 25, True)],
    "tricep_extensions": [Rule("elbow", "max", ">=", 145, "Straighten your arm", 30), Rule("elbow", "min", "<=", 85, "Bend more", 25)],
    "dumbbell_rows": [Rule("elbow", "min", "<=", 115, "Pull higher", 30)],
    "dumbbell_shoulder_press": [Rule("elbow", "max", ">=", 150, "Press all the way up", 30), Rule("elbow", "min", "<=", 100, "Lower further", 20)],
    "lateral_shoulder_raises": [Rule("shoulder", "max", ">=", 75, "Raise to shoulder height", 30), Rule("shoulder", "max", "<=", 115, "Stop at shoulder height", 20)],
    "jumping_jacks": [Rule("shoulder", "max", ">=", 130, "Arms all the way up", 25)],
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


def report(name, ang, k):
    """Judge one rep. ang = joint_angles of the rep's frames, k = its (T, 17, 3) skeletons."""
    side, score, cues, measured = side_view(k), 100, [], {}
    for r in RULES.get(name, []):
        pair = [_reduce(ang[f"{r.metric}_{s}"], r.how) for s in "lr"]
        pair = [v for v in pair if np.isfinite(v)]
        if not pair or (r.side_only and not side):
            continue
        v = float(max(pair) if r.op == ">=" else min(pair))      # judge the better-seen, better-performing side
        measured[f"{r.metric} {r.how}"] = round(v, 1)
        if (v > r.limit) if r.op == "<=" else (v < r.limit):
            score -= r.cost
            cues.append(r.cue)
    if name == "squats" and side and not cues:                      # learned check, at the deepest frame
        global _squat
        _squat = _squat or SquatForm()
        knee = np.nanmean(np.stack([ang["knee_l"], ang["knee_r"]]), 0)
        j = int(np.nanargmin(knee))
        if np.isfinite(k[j, [5, 11, 13, 15], 0]).all() or np.isfinite(k[j, [6, 12, 14, 16], 0]).all():
            fault, p = _squat(np.nan_to_num(k[j]))
            measured["posture"] = f"{fault} {p:.2f}"
            if CUES.get(fault) and p >= 0.8:
                score -= 25
                cues.append(CUES[fault])
    return RepReport(max(score, 0), cues, measured)
