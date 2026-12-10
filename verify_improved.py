"""Verify optimized stereo predictions on matched support, synthetic shifts, and exported PLY clouds.

This script isolates disparity-estimation accuracy from pixel-survival (coverage) shifts by comparing
the original and optimized LR matchers strictly on the common intersection of pixels retained by both.
It also asserts physical in-bounds constraints (x - d >= 0) and exported PLY vertex integrity.
"""
import csv
import json
import numpy as np
from improve import NEW, checked
from stereo import DEV, EVAL, OUT, cv2, predict, scene

summary = json.loads((OUT / "optimized/summary.json").read_text())
print("tolerance", summary["tolerance"])

# 1. Matched-support comparison across all 10 evaluation scenes (4 initial + 6 confirmation).
rows = []
for name in EVAL + NEW:
    imgs, g, c, gt = scene(name)
    a = predict(g, c, "SGBM+LR", 3, 1)
    b = np.load(OUT / "optimized" / f"{name}_disparity.npy")
    ref = np.isfinite(gt) & (gt > 0)
    # Intersection mask: valid ground-truth pixels retained by BOTH LR matchers.
    both = ref & np.isfinite(a) & np.isfinite(b)
    row = dict(scene=name, original=float(abs(a[both] - gt[both]).mean()),
               optimized=float(abs(b[both] - gt[both]).mean()), shared=int(both.sum()))
    rows.append(row)
    print(row)

with (OUT / "optimized/common_pixels.csv").open("w", newline="") as file:
    w = csv.DictWriter(file, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

for subset in [rows[:4], rows[4:]]:
    print([np.mean([r[k] for r in subset]) for k in ("original", "optimized")])

# 2. Synthetic 12-pixel translation & physical in-bounds check (x - d >= 0 everywhere).
l = np.random.default_rng(460).integers(0, 256, (96, 240), dtype=np.uint8)
r = l.copy()
r[:, :-12] = l[:, 12:]
pair = [cv2.cvtColor(i, cv2.COLOR_GRAY2RGB) for i in (l, r)]
p = checked(pair, {"ndisp": "32"}, summary["settings"], summary["tolerance"])
assert np.nanmean(abs(p[12:-12, 40:-40] - 12)) < .15
assert np.all((np.arange(p.shape[1])[None, :] - p)[np.isfinite(p)] >= 0)

# 3. Verify exported binary PLY vertex headers against finite depth counts.
for name in ("Motorcycle", "Jadeplant"):
    file = OUT / "optimized" / f"{name}.ply"
    z = np.load(OUT / "optimized" / f"{name}_depth_m.npy")
    assert f"element vertex {np.isfinite(z).sum()}\n".encode() in file.read_bytes()[:512]
    print(name, np.isfinite(z).sum())
