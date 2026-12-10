"""COCO-17 skeleton helpers: joint angles and the features the recogniser sees."""
import numpy as np

NOSE, LEYE, REYE, LEAR, REAR, LSH, RSH, LEL, REL, LWR, RWR, LHIP, RHIP, LKN, RKN, LAN, RAN = range(17)
FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
BONES = [(LSH, RSH), (LSH, LEL), (LEL, LWR), (RSH, REL), (REL, RWR), (LSH, LHIP), (RSH, RHIP), (LHIP, RHIP),
         (LHIP, LKN), (LKN, LAN), (RHIP, RKN), (RKN, RAN)]
MIN_CONF = 0.3


def angle(a, b, c):
    """Angle ABC in degrees, for points or arrays of points (..., 2)."""
    u, v = a - b, c - b
    return np.degrees(np.abs(np.arctan2(u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0], (u * v).sum(-1))))


def joint_angles(k):
    """k: (..., 17, 3) in pixels. Returns a dict of joint angles; NaN where any joint is not confidently seen."""
    p, c = k[..., :2], k[..., 2]

    def ang(i, j, m):
        a = angle(p[..., i, :], p[..., j, :], p[..., m, :])
        return np.where(np.minimum(np.minimum(c[..., i], c[..., j]), c[..., m]) >= MIN_CONF, a, np.nan)

    out = {}
    for s, sh, el, wr, hip, kn, an in (("l", LSH, LEL, LWR, LHIP, LKN, LAN), ("r", RSH, REL, RWR, RHIP, RKN, RAN)):
        out[f"elbow_{s}"], out[f"knee_{s}"] = ang(sh, el, wr), ang(hip, kn, an)
        out[f"hip_{s}"], out[f"shoulder_{s}"] = ang(sh, hip, kn), ang(hip, sh, el)
        out[f"line_{s}"] = ang(sh, hip, an)                                   # straightness of the whole body
        t = p[..., sh, :] - p[..., hip, :]                                     # torso lean away from vertical
        ok = np.minimum(c[..., sh], c[..., hip]) >= MIN_CONF
        out[f"lean_{s}"] = np.where(ok, np.degrees(np.arctan2(np.abs(t[..., 0]), -t[..., 1])), np.nan)
    return out


def clean(k, fps, max_gap=0.4):
    """Hide unsure joints, bridge short gaps, then smooth lightly. k: (T, 17, 3) in pixels."""
    import pandas as pd
    from scipy.ndimage import gaussian_filter1d
    k = k.astype(np.float64).copy()
    k[~(k[..., 2] >= MIN_CONF)] = np.nan
    f = pd.DataFrame(k[..., :2].reshape(len(k), -1)).interpolate(limit=max(1, int(max_gap * fps)), limit_area="inside")
    xy, miss = f.to_numpy(), f.isna().to_numpy()
    s = max(0.5, 0.06 * fps)
    xy = gaussian_filter1d(np.where(miss, 0, xy), s, axis=0) / np.maximum(gaussian_filter1d((~miss).astype(float), s, axis=0), 1e-6)
    xy[miss] = np.nan
    xy = xy.reshape(len(k), 17, 2)
    return np.concatenate([xy, np.isfinite(xy[..., :1]).astype(float)], -1)


def features(w):
    """Window (T, 17, 3) in pixels -> (T, 51): centred on the hips, scaled by body size, missing joints and face = 0."""
    k = np.nan_to_num(np.asarray(w, np.float32).copy())
    k[:, :5] = 0                                   # the face says nothing about the exercise
    seen = k[..., 2] >= MIN_CONF
    k[~seen] = np.nan
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            hips = np.nanmedian(k[:, [LHIP, RHIP], :2].reshape(-1, 2), 0)
            sh = np.nanmedian(k[:, [LSH, RSH], :2].reshape(-1, 2), 0)
            centre = hips if np.isfinite(hips).all() else sh if np.isfinite(sh).all() else np.zeros(2)
            torso = np.nanmedian(np.linalg.norm(np.nanmean(k[:, [LSH, RSH], :2], 1) - np.nanmean(k[:, [LHIP, RHIP], :2], 1), axis=-1))
            if not np.isfinite(torso) or torso < 1:
                torso = np.nanmax(np.nanmax(k[..., :2].reshape(-1, 2), 0) - np.nanmin(k[..., :2].reshape(-1, 2), 0)) / 3
    k[..., :2] = np.clip((k[..., :2] - centre) / max(float(np.nan_to_num(torso, nan=1)), 1), -6, 6)
    k[..., 2] = seen
    return np.nan_to_num(k).reshape(len(k), 51)
