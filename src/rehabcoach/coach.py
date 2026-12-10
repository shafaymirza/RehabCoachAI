"""The live coach: one skeleton per frame in, exercise + reps + form cues out."""
from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np

from .form import RepReport, report
from .model import CLASSES, FPS, WIN, ExerciseTCN
from .reps import SPEC, RepCounter, signal
from .skeleton import MIN_CONF, features, joint_angles


class Recogniser:
    def __init__(self, weights):
        import torch
        self.torch, self.net = torch, ExerciseTCN()
        self.net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.net.eval()

    def __call__(self, windows):
        """windows: list of (45, 17, 3) pixel skeletons at 15 fps -> (N, classes) probabilities."""
        x = self.torch.tensor(np.stack([features(w) for w in windows]))
        with self.torch.no_grad():
            return self.net(x).softmax(-1).numpy()


class OneEuro:
    """Causal smoother: steady when still, quick when moving."""

    def __init__(self, fps, cutoff=1.5, beta=0.02):
        self.fps, self.cutoff, self.beta, self.x, self.dx = fps, cutoff, beta, None, None

    def _a(self, fc):
        return 1 / (1 + self.fps / (2 * np.pi * fc))

    def __call__(self, x):
        if self.x is None:
            self.x, self.dx = x.copy(), np.zeros_like(x)
            return x
        new = np.isnan(self.x)
        prev = np.where(new, x, self.x)
        d = np.nan_to_num(x - prev) * self.fps
        a = self._a(1.0)
        self.dx = a * d + (1 - a) * self.dx
        a = self._a(self.cutoff + self.beta * np.abs(self.dx))
        self.x = np.where(np.isnan(x), np.nan, a * x + (1 - a) * prev)
        return self.x


@dataclass
class State:
    exercise: str = "rest"
    prob: float = 0.0
    reps: int = 0
    good: int = 0
    cue: str = ""
    cue_frame: int = -10**6
    last: RepReport = None
    signal: float = float("nan")
    history: list = field(default_factory=list)      # (exercise, rep number, RepReport)


class Coach:
    """Set `exercise` to fix the exercise, or leave it as None to recognise it automatically."""

    def __init__(self, fps, recogniser=None, exercise=None):
        if exercise is None and recogniser is None:
            raise ValueError("pass a recogniser, or say which exercise it is")
        self.fps, self.rec, self.fixed = float(fps), recogniser, exercise
        self.buf = deque(maxlen=int(fps * 12))
        self.votes, self.s, self.i = deque(maxlen=5), State(), -1
        self.filter, self.counter, self.t0 = OneEuro(fps), None, 0
        if exercise:
            self._switch(exercise, 1.0)

    def _switch(self, name, prob):
        self.s.exercise, self.s.prob, self.s.reps, self.s.good, self.s.cue, self.s.last = name, prob, 0, 0, "", None
        self.counter = RepCounter(name, self.fps) if name in SPEC else None
        if self.counter and not self.fixed:            # replay the seconds it took to recognise the exercise
            for j, k in list(self.buf)[-int(WIN / FPS * self.fps):]:
                self._count(j, k)

    def _count(self, j, k):
        a = joint_angles(k[None])
        self.s.signal = float(signal(self.s.exercise, a)[0])
        rep = self.counter.update(j, self.s.signal)
        if rep is None:
            return
        seg = np.stack([x for t, x in self.buf if rep.start <= t <= rep.end] or [k])
        r = report(self.s.exercise, joint_angles(seg), seg)
        self.s.reps += 1
        self.s.good += not r.cues
        self.s.last, self.s.cue, self.s.cue_frame = r, (r.cues or ["Good rep"])[0], j
        self.s.history.append((self.s.exercise, self.s.reps, r))

    def update(self, k):
        """k: (17, 3) pixel skeleton or None when nobody is visible. Returns the current State."""
        self.i += 1
        k = np.full((17, 3), np.nan) if k is None else np.asarray(k, float).copy()
        k[~(k[:, 2] >= MIN_CONF)] = np.nan
        k[:, :2] = self.filter(k[:, :2])
        k[:, 2] = np.isfinite(k[:, 0])
        self.buf.append((self.i, k))
        if not self.fixed and self.i % max(1, int(self.fps / 5)) == 0 and len(self.buf) >= WIN / FPS * self.fps:
            t = np.linspace(len(self.buf) - WIN / FPS * self.fps, len(self.buf) - 1, WIN).round().astype(int)
            p = self.rec([np.stack([self.buf[j][1] for j in t])])[0]
            self.votes.append((CLASSES[int(p.argmax())], float(p.max())))
            name, n = Counter(v[0] for v in self.votes if v[1] > 0.5).most_common(1)[0] if any(v[1] > 0.5 for v in self.votes) else ("rest", 0)
            if n >= 4 and name != self.s.exercise:
                self._switch(name, float(p.max()))
                return self.s
        if self.counter:
            self._count(self.i, k)
        return self.s
