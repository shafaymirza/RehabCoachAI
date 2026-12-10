"""Repetition counting from one body signal per exercise."""
from dataclasses import dataclass, field

import numpy as np

from .skeleton import LAN, LEL, LHIP, LSH, LWR, RAN, REL, RHIP, RSH, RWR

# exercise: (signal, smallest swing that counts as a rep, direction of effort: "low" = the hard end is a small value)
SPEC = {
    "squats": ("knee_min", 25, "low"), "lunges": ("knee", 35, "low"), "pushups": ("elbow", 25, "low"),
    "situps": ("hip", 25, "low"), "bicep_curls": ("elbow", 45, "low"), "tricep_extensions": ("elbow", 25, "low"),
    "dumbbell_rows": ("elbow", 25, "low"), "dumbbell_shoulder_press": ("elbow", 40, "high"),
    "lateral_shoulder_raises": ("shoulder", 30, "high"), "jumping_jacks": ("shoulder", 45, "high"),
}


def signal(name, ang):
    """Pick the body signal for an exercise out of joint_angles(). Uses whichever sides are visible."""
    import warnings
    key = SPEC[name][0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pair = np.stack([ang[f"{key.split('_')[0]}_l"], ang[f"{key.split('_')[0]}_r"]])
        return np.nanmin(pair, 0) if key.endswith("_min") else np.nanmean(pair, 0)


@dataclass
class Rep:
    start: int
    peak: int
    end: int
    rom: float          # range of motion, degrees
    extreme: float      # signal value at the hard end


@dataclass
class RepCounter:
    """Online counter. A rep = leave the easy end, reach the hard end, come back, with enough range of motion.

    The turning points adapt to the person: a rep only needs `share` of the swing this person has shown so far.
    """
    name: str
    fps: float = 30.0
    share: float = 0.55
    min_time: float = 0.45
    reps: list = field(default_factory=list)

    def __post_init__(self):
        _, self.min_swing, way = SPEC[self.name]
        self.sign = 1 if way == "low" else -1
        self.hi = self.lo = None
        self.hi_i = self.lo_i = self.start = 0
        self.down = False
        self.swings = []

    def need(self):
        return max(self.min_swing, self.share * float(np.median(self.swings[-5:])) if self.swings else 0)

    def update(self, i, value):
        """Feed one frame. Returns a Rep when one has just finished, else None."""
        if value is None or not np.isfinite(value):
            return None
        v = self.sign * value
        if self.hi is None:
            self.hi = self.lo = v
            self.hi_i = self.lo_i = self.start = i
        if not self.down:
            if v >= self.hi:
                self.hi = v
            if v >= self.hi - 0.15 * self.min_swing:      # still at the easy end: the rep has not started yet
                self.hi_i = i
            if v < self.hi - self.need():
                self.down, self.lo, self.lo_i, self.start = True, v, i, self.hi_i
        else:
            if v < self.lo:
                self.lo, self.lo_i = v, i
            rise = v - self.lo
            if rise >= max(self.min_swing * 0.8, 0.6 * (self.hi - self.lo)):
                swing, ok = self.hi - self.lo, (i - self.start) / self.fps >= self.min_time
                rep = Rep(self.start, self.lo_i, i, float(swing), float(self.sign * self.lo))
                self.down, self.hi, self.hi_i = False, v, i
                if ok:
                    self.swings.append(swing)
                    self.reps.append(rep)
                    return rep
        return None

    def finish(self, i):
        """Call when the set ends. Counts a last rep that reached the hard end but was not returned from."""
        if self.down and (i - self.start) / self.fps >= self.min_time and self.hi - self.lo >= 1.2 * self.need():
            self.reps.append(Rep(self.start, self.lo_i, i, float(self.hi - self.lo), float(self.sign * self.lo)))
            self.down = False
            return self.reps[-1]
        return None


def count(name, ang, fps):
    """Count reps in a whole sequence."""
    c = RepCounter(name, fps)
    for i, v in enumerate(signal(name, ang)):
        c.update(i, v)
    c.finish(len(next(iter(ang.values()))) - 1)
    return c.reps
