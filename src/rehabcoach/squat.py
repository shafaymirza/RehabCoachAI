"""Squat fault model: nine posture measurements at the bottom of a squat, filmed from the side."""
import json
from pathlib import Path

import numpy as np

# Heel lift scores well on the test photos, but the 17 joints have no heel point and it misfires on video, so it gives no cue.
CUES = {"good": None, "bad back": "Chest up", "bad heel": None}


def posture(k):
    """k: (N, 17, 3) -> (N, 9): segment angles and body proportions that do not depend on size or direction."""
    k = np.nan_to_num(np.asarray(k, float))
    p, c = k[..., :2], k[..., 2:]

    def mid(i, j):
        return (p[:, i] * c[:, i] + p[:, j] * c[:, j]) / (c[:, i] + c[:, j] + 1e-6)

    sh, hp, kn, an, he = mid(5, 6), mid(11, 12), mid(13, 14), mid(15, 16), mid(0, 0)
    face = np.sign(kn[:, 0] - hp[:, 0])

    def seg(a, b):
        d = b - a
        return np.degrees(np.arctan2(-d[:, 1], d[:, 0] * face))

    leg, tor = np.linalg.norm(kn - an, axis=1) + 1e-6, np.linalg.norm(sh - hp, axis=1)
    return np.stack([seg(hp, sh), seg(hp, kn), seg(an, kn), seg(sh, he), tor / leg, (hp[:, 1] - kn[:, 1]) / leg,
                     (sh[:, 0] - an[:, 0]) * face / leg, (kn[:, 0] - an[:, 0]) * face / leg, (hp[:, 0] - an[:, 0]) * face / leg], 1)


class SquatForm:
    def __init__(self, path=Path(__file__).with_name("squat_form.json")):
        m = json.loads(Path(path).read_text())
        self.classes = m["classes"]
        self.mean, self.scale, self.w, self.b = (np.array(m[x]) for x in ("mean", "scale", "coef", "intercept"))

    def __call__(self, k):
        """One skeleton (17, 3) -> (class, probability)."""
        z = (posture(np.asarray(k)[None])[0] - self.mean) / self.scale @ self.w.T + self.b
        e = np.exp(z - z.max())
        i = int(e.argmax())
        return self.classes[i], float(e[i] / e.sum())
