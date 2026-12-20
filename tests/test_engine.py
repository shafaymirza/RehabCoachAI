import numpy as np
import pytest

from rehabcoach.coach import Coach
from rehabcoach.form import report
from rehabcoach.reps import RepCounter
from rehabcoach.skeleton import angle, features, joint_angles
from rehabcoach.squat import SquatForm, posture


def body(knee=170.0, flip=False):
    """A side-on stick figure squatting to the given knee angle."""
    k = np.zeros((17, 3))
    k[:, 2] = 1
    an, t = np.array([300.0, 600.0]), np.radians((180 - knee) / 2)
    kn = an + 120 * np.array([np.sin(t), -np.cos(t)])
    hp = kn + 120 * np.array([-np.sin(t), -np.cos(t)])
    sh = hp + 150 * np.array([0.2, -0.98])
    for i, p in {0: sh + [10, -60], 5: sh, 6: sh, 7: sh + [40, 50], 8: sh + [40, 50], 9: sh + [90, 40], 10: sh + [90, 40],
                 11: hp, 12: hp, 13: kn, 14: kn, 15: an, 16: an}.items():
        k[i, :2] = p
    k[1:5, :2] = k[0, :2]
    if flip:
        k[:, 0] = 800 - k[:, 0]
    return k


def wave(reps, fps=30, seconds=2.0, lo=80, hi=170):
    t = np.arange(int(reps * seconds * fps) + 5) / fps
    return (hi + lo) / 2 + (hi - lo) / 2 * np.cos(2 * np.pi * t / seconds)


def test_angle():
    assert angle(np.array([0.0, 1]), np.array([0.0, 0]), np.array([1.0, 0])) == pytest.approx(90)


def test_hidden_joint_gives_no_angle():
    k = body()
    k[[13, 14], 2] = 0
    assert np.isnan(joint_angles(k)["knee_l"])


@pytest.mark.parametrize("reps", [1, 5, 10])
def test_counts_clean_reps(reps):
    c = RepCounter("squats", 30)
    for i, v in enumerate(wave(reps)):
        c.update(i, v)
    assert len(c.reps) == reps


def test_ignores_shaking_and_gaps():
    rng, c = np.random.default_rng(0), RepCounter("squats", 30)
    v = wave(6) + rng.normal(0, 4, len(wave(6)))
    v[::17] = np.nan
    for i, x in enumerate(v):
        c.update(i, x)
    assert len(c.reps) == 6


def test_standing_still_is_not_a_rep():
    c = RepCounter("squats", 30)
    for i, v in enumerate(165 + np.random.default_rng(1).normal(0, 3, 600)):
        c.update(i, v)
    assert not c.reps


def test_coach_end_to_end():
    c = Coach(30, exercise="squats")
    for v in wave(4):
        s = c.update(body(v))
    assert s.reps == 4 and s.last is not None


def test_shallow_squat_is_told_to_go_lower():
    k = np.stack([body(v) for v in (170, 140, 125, 140, 170)])
    assert "Go lower" in report("squats", joint_angles(k), k).cues


def test_nobody_in_view():
    c = Coach(30, exercise="pushups")
    for _ in range(60):
        s = c.update(None)
    assert s.reps == 0


def test_features_ignore_size_and_position():
    w = np.stack([body(v) for v in wave(1)[:45]]).astype(np.float32)
    big = w.copy()
    big[..., :2] = big[..., :2] * 1.7 + 90
    assert np.allclose(features(w), features(big), atol=1e-3)


def test_squat_posture_ignores_direction_and_size():
    a, b = body(80), body(80, flip=True)
    b[:, :2] *= 2
    assert np.allclose(posture(a[None]), posture(b[None]), atol=1e-6)
    assert SquatForm()(a)[0] in ("good", "bad back", "bad heel")


def test_window_draws_any_shape():
    from rehabcoach.coach import State
    from rehabcoach.window import Window
    for h, w in ((720, 1280), (1920, 1080), (480, 640)):
        assert Window().render(np.zeros((h, w, 3), np.uint8), None, State(), 0, 25, 25).shape[1] == 1080
