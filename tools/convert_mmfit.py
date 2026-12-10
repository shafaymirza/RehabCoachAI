"""MM-Fit 2D poses (OpenPose order) -> COCO-17 skeletons at 15 fps, one .npz per session."""
import glob, numpy as np
COCO = [0, 15, 14, 17, 16, 5, 2, 6, 3, 7, 4, 11, 8, 12, 9, 13, 10]      # OpenPose index of each COCO joint
for f in sorted(glob.glob("data/raw/mmfit/w*_pose_2d.npy")):
    a = np.load(f); w = f.replace("\\", "/").split("/")[-1][:3]; fr = a[0, :, 0].astype(int); m = fr % 2 == 0
    _, u = np.unique(fr[m], return_index=True); p = a[:, m][:, u][:, :, 1:][:, :, COCO]
    ok = (p > 1).all(0) & np.isfinite(p).all(0); k = np.stack([p[0], p[1], ok], -1).astype(np.float32); k[~ok] = 0
    np.savez_compressed(f"data/kpts/{w}.npz", idx=fr[m][u], kp=k, W=1.0, H=1.0, fps=30.0); print(w, k.shape, round(float(ok.mean()), 3), k[ok][:, :2].max(0))
