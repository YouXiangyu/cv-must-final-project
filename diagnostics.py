"""Audit depth scale, rejected matches, and the geometric sign of the stereo pipeline.

Verification checks performed:
1. Synthetic 12-pixel horizontal shift recovery across BM, SGBM, and SGBM+LR.
2. Photometric backward-warping check confirming PFM vertical orientation and disparity sign.
3. Exact numeric consistency between saved disparity maps, metric depth maps, and calibration formula.
4. PLY binary header vertex count check and accuracy audit of rejected matches (`removed_bad2`).
"""
import csv
from stereo import DEV, EVAL, OUT, METHODS, cv2, json, make_cloud, metrics, np, plt, predict, scene


def plot_depth(rgb, z):
    """Render side-by-side left camera RGB image and metric depth map (metres)."""
    fig, ax = plt.subplots(1, 2, figsize=(5.1, 2.35), layout="constrained")
    ax[0].imshow(rgb)
    view = ax[1].imshow(z, cmap=plt.get_cmap("plasma").with_extremes(bad="#ddd"),
                        vmin=0, vmax=np.nanpercentile(z, 99))
    for panel, title in zip(ax, ("Left view", "Depth")):
        panel.set_title(title, fontsize=13)
        panel.axis("off")
    bar = fig.colorbar(view, ax=ax, location="bottom", shrink=.66, aspect=30, pad=.02)
    bar.set_label("Depth (m)", fontsize=12)
    bar.ax.tick_params(labelsize=11)
    fig.savefig(OUT / "depth.png", dpi=240)
    plt.close(fig)


def main():
    """Run all geometric sanity assertions and export per-scene rejection and depth error audit."""
    run = json.loads((OUT/"experiment.json").read_text())
    cfg = run["settings"]
    # Check 1: Known 12-px synthetic translation on random texture must be recovered within 0.15 px.
    rng = np.random.default_rng(460)
    left = rng.integers(0, 256, (96, 240), dtype=np.uint8)
    right = left.copy()
    right[:, :-12] = left[:, 12:]
    for method in METHODS:
        d = predict([left,right], {"ndisp": "32"}, method, cfg["BM" if method=="BM" else "SGBM"])
        crop = d[12:-12, 40:-40]
        assert np.isfinite(crop).mean() > .98 and np.nanmean(abs(crop-12)) < .15

    rows=[]
    for name in DEV + EVAL:
        imgs, gray, c, gt = scene(name)
        # Check 2: Warping right image at (x - gt, y) must reduce photometric difference to left image.
        y,x = np.indices(gt.shape,dtype=np.float32)
        valid = np.isfinite(gt) & (gt>0)
        warped = cv2.remap(gray[1], x-np.where(valid,gt,0), y, cv2.INTER_LINEAR)
        mask = valid & (x>=gt)
        assert np.abs(gray[0].astype(float)-warped)[mask].mean() < np.abs(gray[0].astype(float)-gray[1])[mask].mean()
        if name in DEV: continue
        # Check 3: Audit what fraction of valid predictions removed by baseline LR were actually > 2 px off.
        raw = predict(gray,c,"SGBM",cfg["SGBM"])
        retained = np.load(OUT/f"{name}_disparity.npy")
        z = np.load(OUT/f"{name}_depth_m.npy")
        kept = valid & np.isfinite(retained)
        removed = valid & np.isfinite(raw) & ~kept
        assert np.array_equal(retained[kept],raw[kept])
        focal=float(c["cam0"].strip("[]").split()[0])
        numerator=focal*float(c["baseline"])/1000
        gt_z=numerator/(gt[kept]+float(c["doffs"]))
        np.testing.assert_allclose(z[kept],numerator/(retained[kept]+float(c["doffs"])), rtol=1e-6)
        # Check 4: Confirm exported PLY vertex count matches finite positive depth pixels.
        with (OUT/f"{name}.ply").open("rb") as file:
            header=file.read(512).split(b"end_header\n")[0].decode()
        assert f"element vertex {np.isfinite(z).sum()}\n" in header+"\n"
        rows.append(dict(scene=name,removed_bad2=100*float((abs(raw[removed]-gt[removed])>2).mean()),
                         retained_depth_mae_m=float(abs(z[kept]-gt_z).mean()),vertices=int(np.isfinite(z).sum())))
        if name=="Motorcycle":
            plot_depth(imgs[0], z)
    with (OUT/"depth_audit.csv").open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(rows)


if __name__=="__main__":
    main()

