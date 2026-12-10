"""Reproduce the Middlebury quarter-resolution baseline stereo reconstruction experiment.

Key modules:
- Archive preparation & PFM parsing (`prepare`, `pfm`, `scene`)
- Dense disparity estimation & mirrored left-right consistency check (`disparity`, `predict`)
- Quantitative evaluation & development-set hyperparameter selection (`metrics`, `tune`)
- Metric 3D triangulation, binary PLY export, and diagnostic visualizations (`make_cloud`, `plot_*`)
"""
import argparse
import csv
import hashlib
import io
import json
import math
import platform
import time
import urllib.request
import zipfile
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "results"
# Disjoint scene split: 2 development scenes for tuning, 4 held-out scenes for baseline diagnosis.
DEV = ("Adirondack", "Piano")
EVAL = ("Motorcycle", "Pipes", "Playroom", "Recycle")
ARCHIVES = {
    "MiddEval3-data-Q.zip": "a1411f283b523541e0d2e8b3a1dd6618974a0e539aea0122490791a041fffc09",
    "MiddEval3-GT0-Q.zip": "489b6a4015951a3c865aa54c0f37dcb648b5d0efad8019264e22499cef35ca45",
}
METHODS = ("BM", "SGBM", "SGBM+LR")


def prepare():
    """Download official Middlebury v3 quarter-resolution archives and verify SHA-256 checksums."""
    DATA.mkdir(exist_ok=True)
    for name, expected in ARCHIVES.items():
        path = DATA / name
        if not path.exists():
            # Download to a temporary .part file first so interrupted transfers never leave corrupt zips.
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve("https://vision.middlebury.edu/stereo/submit3/zip/" + name, tmp)
            if hashlib.sha256(tmp.read_bytes()).hexdigest() != expected:
                raise ValueError("Unexpected archive checksum: " + name)
            tmp.replace(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Unexpected archive checksum: " + name)


def pfm(raw):
    """Decode a single-channel Portable FloatMap (PFM) disparity image into top-down pixel coordinates."""
    stream = io.BytesIO(raw)
    assert stream.readline().strip() == b"Pf"
    w, h = map(int, stream.readline().split())
    scale = float(stream.readline().strip())
    a = np.frombuffer(stream.read(), dtype="<f4" if scale < 0 else ">f4")
    # Middlebury stores pixel disparities directly; negative scale indicates little-endian,
    # and PFM scanlines are stored bottom-to-top so flipud restores standard image row order.
    return np.flipud(a.reshape(h, w)).copy()


def scene(name):
    """Load rectified RGB pair, grayscale views, calibration dictionary, and ground-truth disparity."""
    prefix = "MiddEval3/trainingQ/" + name + "/"
    with zipfile.ZipFile(DATA / "MiddEval3-data-Q.zip") as archive:
        calib = dict(line.split("=", 1) for line in archive.read(prefix+"calib.txt").decode().splitlines() if "=" in line)
        imgs = [np.array(Image.open(io.BytesIO(archive.read(prefix+f"im{i}.png"))).convert("RGB")) for i in (0, 1)]
    with zipfile.ZipFile(DATA / "MiddEval3-GT0-Q.zip") as archive:
        gt = pfm(archive.read(prefix+"disp0GT.pfm"))
    assert gt.shape == imgs[0].shape[:2] == imgs[1].shape[:2] == (int(calib["height"]), int(calib["width"]))
    gray = [cv2.cvtColor(a, cv2.COLOR_RGB2GRAY) for a in imgs]
    return imgs, gray, calib, gt


def disparity(left, right, ndisp, block, kind):
    """Run single-pass OpenCV Block Matching (BM) or Semi-Global Block Matching (SGBM).

    OpenCV returns disparities encoded as 16-bit signed fixed-point integers with 4 fractional bits;
    dividing by 16 yields pixel disparities, and nonpositive values mark invalid/unmatched pixels.
    """
    if kind == "BM":
        matcher = cv2.StereoBM_create(ndisp, block)
        matcher.setUniquenessRatio(5)
        matcher.setTextureThreshold(0)
    else:
        # Smoothness penalties scale quadratically with block width b: P1 = 8*b^2, P2 = 32*b^2.
        # Internal disp12MaxDiff is set to 255 so left-right filtering is controlled explicitly in predict().
        matcher = cv2.StereoSGBM_create(minDisparity=0, numDisparities=ndisp, blockSize=block,
            P1=8*block**2, P2=32*block**2, uniquenessRatio=5, speckleWindowSize=0,
            disp12MaxDiff=255, mode=cv2.STEREO_SGBM_MODE_SGBM)
    values = matcher.compute(left, right).astype(np.float32) / 16
    values[values <= 0] = np.nan
    return values


def predict(gray, calib, method, block, tolerance=1):
    """Predict left-view disparity, optionally enforcing an explicit mirrored left-right check."""
    left, right = gray
    # OpenCV stereo matchers require numDisparities to be a positive multiple of 16.
    ndisp = 16 * math.ceil(int(calib["ndisp"]) / 16)
    d = disparity(left, right, ndisp, block, method)
    if method == "SGBM+LR":
        # Swap and horizontally mirror both views so the right-to-left search remains a positive
        # horizontal shift, then unmirror the resulting right disparity map back to right-image coords.
        dr = disparity(right[:, ::-1].copy(), left[:, ::-1].copy(), ndisp, block, "SGBM")[:, ::-1]
        y, x = np.indices(d.shape)
        # Project each left pixel (x, y) to its predicted right-view partner x_R = round(x - d_L(x, y)).
        xr = np.rint(x - np.nan_to_num(d)).astype(int)
        inside = (xr >= 0) & (xr < d.shape[1])
        consistent = np.abs(d - dr[y, xr.clip(0, d.shape[1]-1)]) <= tolerance
        d[~(inside & consistent)] = np.nan
    return d


def metrics(d, gt):
    """Score predicted disparity against finite positive reference disparities.

    - mae / bad2: evaluated over retained valid reference pixels (accuracy of surviving points).
    - coverage: percentage of valid reference pixels with a finite predicted disparity.
    - good2: percentage of ALL valid reference pixels reconstructed within 2 px (holes earn no credit).
    """
    reference = np.isfinite(gt) & (gt > 0)
    kept = reference & np.isfinite(d)
    errors = np.abs(d[kept] - gt[kept])
    return dict(mae=float(errors.mean()), bad2=100*float((errors > 2).mean()),
                coverage=100*int(kept.sum())/int(reference.sum()),
                good2=100*int((errors <= 2).sum())/int(reference.sum()))


def tune(dev):
    """Select block sizes and LR consistency threshold exclusively on the two development scenes."""
    records = []
    selected = {}
    # Stage 1: Pick window width maximizing mean Good-2 on development scenes.
    for method, sizes in [("BM", [5, 9, 15]), ("SGBM", [3, 5, 7])]:
        scores = []
        for size in sizes:
            rows = [metrics(predict(gray, c, method, size), gt) for _, gray, c, gt in dev]
            value = float(np.mean([r["good2"] for r in rows]))
            scores.append(value)
            records.append(dict(method=method, block=size, good2=value))
        selected[method] = sizes[int(np.argmax(scores))]
    # Stage 2: Select lowest development MAE subject to retaining at least 85% of raw SGBM coverage.
    choices = []
    for tol in (0.5, 1, 2):
        filtered, retention = [], []
        for _, gray, c, gt in dev:
            raw = metrics(predict(gray, c, "SGBM", selected["SGBM"]), gt)
            row = metrics(predict(gray, c, "SGBM+LR", selected["SGBM"], tol), gt)
            filtered.append(row["mae"])
            retention.append(row["coverage"]/raw["coverage"])
        err, retained = float(np.mean(filtered)), float(np.mean(retention))
        choices.append((tol, err, retained))
        records.append(dict(method="SGBM+LR", tolerance=tol, mae=err, retention=retained))
    feasible = [v for v in choices if v[2] >= .85]
    selected["tolerance"] = (min(feasible, key=lambda v:v[1]) if feasible else max(choices,key=lambda v:v[2]))[0]
    return selected, records


def make_cloud(name, rgb, d, c, output=OUT, right_image=None):
    """Triangulate surviving disparities into metric 3D coordinates (metres) and export a colored binary PLY."""
    # Parse left camera intrinsics matrix cam0 = [fx 0 cx; 0 fy cy; 0 0 1].
    K = np.array([row.split() for row in c["cam0"].strip("[]").split(";")], float)
    y, x = np.indices(d.shape)
    # Metric triangulation: Z = fx * B / (d + doffs), converting baseline B from millimetres to metres.
    # Here doffs = c_{x,R} - c_{x,L} accounts for any principal-point horizontal offset after rectification.
    z = K[0,0] * float(c["baseline"]) / (d + float(c["doffs"])) / 1000
    # Back-project pixels into the left camera frame (X right, Y down, Z forward along optical axis).
    xyz = np.stack(((x-K[0,2])*z/K[0,0], (y-K[1,2])*z/K[1,1], z), axis=-1)
    valid = np.isfinite(z) & (z > 0)
    points, colors = xyz[valid].astype("<f4"), rgb[valid]
    vertices = np.empty(len(points), dtype=[("xyz","<f4",(3,)),("rgb","u1",(3,))])
    vertices["xyz"], vertices["rgb"] = points, colors
    header = f"ply\nformat binary_little_endian 1.0\ncomment camera coordinates in metres\nelement vertex {len(points)}\n"
    header += "property float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    with (output / f"{name}.ply").open("wb") as file:
        file.write(header.encode()); file.write(vertices.tobytes())
    np.save(output / f"{name}_depth_m.npy", z)
    if name == "Motorcycle":
        plot_cloud(points, colors, output)
    if right_image is not None:
        plot_reconstruction(rgb, right_image, z, points, colors, output)
    return len(points)


def plot_reconstruction(left, right, depth, points, colors, output):
    """Compare the rectified inputs with metric depth and the same cloud viewed obliquely."""
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.65))
    fig.subplots_adjust(left=.012, right=.986, top=.79, bottom=.22, wspace=.09)
    axes[0].imshow(left)
    axes[1].imshow(right)
    # Use the same limits for every displayed pixel, leaving unmatched depths gray.
    limits = np.floor(np.nanmin(depth)), np.ceil(np.nanpercentile(depth, 99))
    palette = plt.get_cmap("plasma").with_extremes(bad="#dddddd")
    depth_image = axes[2].imshow(depth, cmap=palette, vmin=limits[0], vmax=limits[1])
    # Project all PLY vertices from a camera turned 24 degrees about the vertical.
    angle = np.deg2rad(24)
    x, y, z = (points - np.median(points, axis=0)).T
    horizontal = x * np.cos(angle) + z * np.sin(angle)
    forward = z * np.cos(angle) - x * np.sin(angle)
    far_to_near = np.argsort(forward)[::-1]
    axes[3].scatter(horizontal[far_to_near], -y[far_to_near], c=colors[far_to_near]/255.,
                    s=.18, linewidths=0, rasterized=True)
    axes[3].set_aspect("equal")
    axes[3].margins(.015)
    for ax, title in zip(axes, ("Left camera", "Right camera", "Depth map", "3D point cloud")):
        slot = ax.get_position(original=True)
        fig.text(slot.x0 + slot.width/2, .805, title, ha="center", fontsize=17)
        ax.axis("off")
    bounds = axes[2].get_position()
    bar = fig.colorbar(depth_image, cax=fig.add_axes([bounds.x0+.02, .112, bounds.width-.04, .032]),
                       orientation="horizontal", ticks=np.arange(limits[0], limits[1]+1))
    bar.ax.tick_params(labelsize=10, pad=1)
    bar.set_label("Depth along camera axis (m)", fontsize=10, labelpad=0)
    fig.text(.25,.94,"INPUT  /  TWO PHOTOGRAPHS",ha="center",color="#006b67",size=13,weight="bold")
    fig.text(.75,.94,"OUTPUT  /  OPTIMIZED RECONSTRUCTION",ha="center",color="#006b67",size=13,weight="bold")
    fig.savefig(output/"Motorcycle_reconstruction.png", dpi=170, bbox_inches="tight", pad_inches=.045)
    plt.close(fig)


def plot_cloud(points, colors, output):
    """Render static 3D point-cloud view (`cloud.png`) and cropped rotating turntable (`cloud_rotation.gif`)."""
    from PIL import ImageChops
    sample = points[::10]
    fig = plt.figure(figsize=(6.2, 4.0))
    ax = fig.add_subplot(projection="3d")
    ax.scatter(sample[:,0],sample[:,2],-sample[:,1],s=.7,c=colors[::10]/255.,depthshade=False)
    ax.set(xlabel="X (m)", ylabel="Z (m)", zlabel="", proj_type="ortho")
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(plt.MaxNLocator(nbins=3, integer=True))
        axis.set_pane_color((1, 1, 1, 0))
    ax.tick_params(labelsize=9, pad=0)
    ax.text2D(.94, .79, "Up (m)", transform=ax.transAxes, ha="center", fontsize=10)
    ax.set_position([0.10, 0.10, 0.8, 0.86])
    ax.set_box_aspect(np.maximum(np.ptp(sample,axis=0)[[0,2,1]],.01))
    ax.view_init(20, -62)
    fig.savefig(output/"cloud.png",dpi=220, bbox_inches="tight", pad_inches=.15)
    frames=[]
    for az in list(range(-83,-42,4))+list(range(-43,-82,-4)):
        ax.view_init(13,az)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy()))
    # Crop outer whitespace consistently across all frames so the rotating cloud fills its display area.
    bg = Image.new("RGB", frames[0].size, (255, 255, 255))
    boxes = [ImageChops.difference(f, bg).getbbox() for f in frames]
    boxes = [b for b in boxes if b]
    if boxes:
        w, h = frames[0].size
        crop = (max(0, min(b[0] for b in boxes) - 10), max(0, min(b[1] for b in boxes) - 10),
                min(w, max(b[2] for b in boxes) + 10), min(h, max(b[3] for b in boxes) + 10))
        frames = [f.crop(crop) for f in frames]
    frames[0].save(output/"cloud_rotation.gif",save_all=True,append_images=frames[1:],duration=140,loop=0)
    plt.close(fig)


def slide_disparities(path, maps, max_disp, highlight_border=False, compare_border=None):
    """Render the same scene at one disparity scale for side-by-side inspection."""
    from matplotlib.patches import Rectangle
    fig, axes = plt.subplots(1, len(maps), figsize=(3.6 * len(maps), 3.0), layout="constrained")
    cmap = plt.get_cmap("viridis").with_extremes(bad="#d5d5d5")
    for ax, (title, disparity_map) in zip(axes, maps):
        ax.imshow(disparity_map, cmap=cmap, vmin=0, vmax=max_disp, interpolation="nearest")
        ax.set_title(title, fontsize=15, weight="medium")
        ax.axis("off")
    if highlight_border:
        checked = maps[-1][1]
        first_valid = np.flatnonzero(np.isfinite(checked).any(axis=0))[0]
        axes[-1].add_patch(Rectangle((2, 2), first_valid - 3, checked.shape[0] - 5,
                                     fill=False, edgecolor="#c82031", linewidth=2.2))
    if compare_border is not None and len(maps) >= 2:
        h = maps[0][1].shape[0]
        axes[0].add_patch(Rectangle((2, 2), compare_border - 3, h - 5,
                                    fill=False, edgecolor="#c82031", linewidth=2.4))
        axes[1].add_patch(Rectangle((2, 2), compare_border - 3, h - 5,
                                    fill=False, edgecolor="#00857c", linewidth=2.4))
    fig.savefig(path, dpi=180, bbox_inches="tight", pad_inches=.04)
    plt.close(fig)


def plot_method_diagram(output):
    """Render schematic diagrams of the boundary-aware two-pass pipeline for the report and slides."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

    def box(ax, x, y, w, h, title, sub, edge="#006b67", face="#eef6f5", tsize=10.5, ssize=9.0):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.025",
                                    facecolor=face, edgecolor=edge, linewidth=1.6))
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center",
                fontsize=tsize, fontweight="bold", color="#182b36")
        ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center",
                fontsize=ssize, color="#3a4d54")

    def arrow(ax, x0, y0, x1, y1, color="#006b67"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>,head_length=6,head_width=3.5",
                                     mutation_scale=1.2, linewidth=1.7, color=color))

    # 1. Single-column stacked diagram for the IEEEtran report (Section III).
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.4, 4.7),
                                   gridspec_kw={"height_ratios": [1.15, 1.25]})
    fig.subplots_adjust(left=.01, right=.99, top=.97, bottom=.03, hspace=.18)
    for ax in (ax1, ax2):
        ax.set_xlim(-0.02, 1.02); ax.set_ylim(0, 1); ax.axis("off")

    ax1.text(0.0, 0.96, "(a) Two-pass boundary-aware stereo reconstruction pipeline",
             fontsize=10.8, fontweight="bold", color="#182b36", va="top")
    box(ax1, 0.005, 0.16, 0.185, 0.54, "Rectified Pair", "Pad left col by D\n(BORDER_REPLICATE)", tsize=9.2, ssize=7.9)
    box(ax1, 0.235, 0.48, 0.235, 0.30, "Forward 3-Way SGBM", "Crop & x - d_L >= 0", tsize=8.9, ssize=7.9)
    box(ax1, 0.235, 0.08, 0.235, 0.30, "Mirrored 3-Way SGBM", "Swap/flip -> d_R", tsize=8.9, ssize=7.9)
    box(ax1, 0.515, 0.16, 0.22, 0.54, "Reverse Check", "|d_L - d_R(x_R,y)| <= tau\ntau = 0.5 px", tsize=9.2, ssize=7.9)
    box(ax1, 0.78, 0.16, 0.21, 0.54, "3D Point Cloud", "Z = f_x B / (d + doffs)\nMetric RGB PLY",
        edge="#182b36", face="#f4f7f8", tsize=9.2, ssize=7.9)
    arrow(ax1, 0.205, 0.53, 0.222, 0.62)
    arrow(ax1, 0.205, 0.33, 0.222, 0.24)
    arrow(ax1, 0.485, 0.62, 0.502, 0.52)
    arrow(ax1, 0.485, 0.24, 0.502, 0.35)
    arrow(ax1, 0.75, 0.43, 0.767, 0.43)

    ax2.text(0.0, 0.96, "(b) Why left-border support fails and how column replication + in-bounds check fixes it",
             fontsize=10.8, fontweight="bold", color="#182b36", va="top")
    # Standard matcher row
    ax2.text(0.0, 0.65, "Standard\n(no pad)", fontsize=9.2, fontweight="bold", color="#a1202e", va="center")
    ax2.add_patch(Rectangle((0.18, 0.52), 0.28, 0.26, facecolor="#f4dfe2", edgecolor="#c82031", lw=1.5, ls="--"))
    ax2.add_patch(Rectangle((0.46, 0.52), 0.53, 0.26, facecolor="#dff0ed", edgecolor="#006b67", lw=1.5))
    ax2.text(0.32, 0.65, "Dead strip (0 <= x < D)\nSearch window overflows", ha="center", va="center", fontsize=8.2, color="#8a1824")
    ax2.text(0.725, 0.65, "Valid search support (x >= D)", ha="center", va="center", fontsize=8.8, color="#182b36")
    # Border-extended row
    ax2.text(0.0, 0.22, "Optimized\n(pad + check)", fontsize=9.2, fontweight="bold", color="#006b67", va="center")
    ax2.add_patch(Rectangle((0.18, 0.09), 0.17, 0.26, facecolor="#eceff1", edgecolor="#6c7a80", lw=1.3, ls=":"))
    ax2.add_patch(Rectangle((0.35, 0.09), 0.25, 0.26, facecolor="#bfe5df", edgecolor="#006b67", lw=1.8))
    ax2.add_patch(Rectangle((0.60, 0.09), 0.39, 0.26, facecolor="#dff0ed", edgecolor="#006b67", lw=1.5))
    ax2.text(0.265, 0.22, "Replicated pad\n(-D <= x < 0)", ha="center", va="center", fontsize=8.0, color="#42545b")
    ax2.text(0.475, 0.22, "Recovered border!\nKeep if x - d_L >= 0", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#00524e")
    ax2.text(0.795, 0.22, "Interior support\n(drop if x - d_L < 0)", ha="center", va="center", fontsize=8.3, color="#182b36")
    fig.savefig(output / "pipeline_report.png", dpi=240, bbox_inches="tight", pad_inches=.05)
    plt.close(fig)

    # 2. Wide visual schematic for Slide 3 (left-border geometry + reverse check visual).
    fig, ax = plt.subplots(figsize=(11.8, 2.25))
    fig.subplots_adjust(left=.01, right=.99, top=.95, bottom=.05)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.005, 0.89, "Left-border search support: why a gray strip appears when x < D (ndisp), and how we recover valid matches",
            fontsize=12.6, fontweight="bold", color="#182b36")
    # Top bar: standard
    ax.text(0.005, 0.56, "Standard SGBM:", fontsize=11.5, fontweight="bold", color="#b02230", va="center")
    ax.add_patch(Rectangle((0.165, 0.43), 0.285, 0.26, facecolor="#f4dfe2", edgecolor="#c82031", lw=1.8, ls="--"))
    ax.add_patch(Rectangle((0.45, 0.43), 0.54, 0.26, facecolor="#dff0ed", edgecolor="#006b67", lw=1.6))
    ax.text(0.3075, 0.56, "Unmatched border strip (x < D)", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#9c1b28")
    ax.text(0.72, 0.56, "Standard search domain (x >= D)", ha="center", va="center", fontsize=10.8, color="#182b36")
    # Bottom bar: optimized
    ax.text(0.005, 0.19, "Optimized SGBM:", fontsize=11.5, fontweight="bold", color="#006b67", va="center")
    ax.add_patch(Rectangle((0.165, 0.06), 0.165, 0.26, facecolor="#eceff1", edgecolor="#75868d", lw=1.5, ls=":"))
    ax.add_patch(Rectangle((0.33, 0.06), 0.26, 0.26, facecolor="#b9e4dd", edgecolor="#006b67", lw=2.0))
    ax.add_patch(Rectangle((0.59, 0.06), 0.40, 0.26, facecolor="#dff0ed", edgecolor="#006b67", lw=1.6))
    ax.text(0.2475, 0.19, "Pad left col (-D..0)", ha="center", va="center", fontsize=10.0, color="#42545b")
    ax.text(0.46, 0.19, "Recovered! (keep x - d_L >= 0)", ha="center", va="center", fontsize=10.3, fontweight="bold", color="#004f4b")
    ax.text(0.79, 0.19, "Interior + drop out-of-image (x - d_L < 0)", ha="center", va="center", fontsize=10.3, color="#182b36")
    fig.savefig(output / "border_geometry.png", dpi=200, bbox_inches="tight", pad_inches=.05)
    plt.close(fig)


def plot_error(name, image, raw, filtered, gt):
    """Plot rectified left view alongside capped absolute disparity error maps before and after LR check."""
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.05))
    fig.subplots_adjust(left=.01, right=.99, top=.89, bottom=.24, wspace=.04)
    axes[0].imshow(image)
    axes[0].set_title(name, fontsize=14, weight="medium")
    for ax, values, label in zip(axes[1:], (raw, filtered), ("SGBM", "SGBM + LR")):
        error = np.where(np.isfinite(gt) & (gt > 0), np.abs(values - gt), np.nan)
        view = ax.imshow(error, cmap=plt.get_cmap("magma").with_extremes(bad="#ccc"), vmin=0, vmax=5)
        ax.set_title(label, fontsize=14, weight="medium")
    for ax in axes:
        ax.axis("off")
    bar = fig.colorbar(view, cax=fig.add_axes([.36, .13, .55, .045]), orientation="horizontal")
    bar.set_label("Absolute error (px)", fontsize=15, labelpad=1)
    bar.ax.tick_params(labelsize=13)
    fig.savefig(OUT / f"{name}_error.png", dpi=180, bbox_inches="tight", pad_inches=.07)
    plt.close(fig)


def run():
    """Execute full baseline tuning on DEV and quantitative evaluation + 3D export on EVAL scenes."""
    prepare()
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True)
    selected, sweep = tune([scene(s) for s in DEV])
    rows=[]
    for name in EVAL:
        imgs, gray, c, gt = scene(name)
        predictions={}
        for method in METHODS:
            block = selected["BM" if method=="BM" else "SGBM"]
            args = gray,c,method,block,selected["tolerance"]
            d = predict(*args)
            times = []
            for _ in range(5):
                start = time.perf_counter()
                predict(*args)
                times.append(1000*(time.perf_counter()-start))
            predictions[method]=d
            rows.append(dict(scene=name, method=method, **metrics(d,gt), ms=float(np.median(times))))
        raw, filtered = predictions["SGBM"], predictions["SGBM+LR"]
        make_cloud(name,imgs[0],filtered,c)
        np.save(OUT/f"{name}_disparity.npy",filtered)
        if name=="Motorcycle":
            reference=np.where(np.isfinite(gt) & (gt>0), gt, np.nan)
            slide_disparities(OUT / "Motorcycle_baseline.png", [("Ground truth", reference),
                              ("SGBM", raw), ("SGBM + LR", filtered)], int(c["ndisp"]), True)
            fig,axes=plt.subplots(2,3,figsize=(10,5.0),layout="constrained")
            axes[0,0].imshow(imgs[0]); axes[0,0].set_title("Left view", fontsize=14.5, weight="medium")
            axes[0,1].imshow(imgs[1]); axes[0,1].set_title("Right view", fontsize=14.5, weight="medium")
            cm=plt.get_cmap("viridis").with_extremes(bad="#ddd")
            for ax,values,label in zip([axes[0,2],*axes[1]], [reference,*predictions.values()],["Ground truth",*METHODS]):
                view=ax.imshow(values,cmap=cm,vmin=0,vmax=int(c["ndisp"]))
                ax.set_title(label, fontsize=14.5, weight="medium")
            for ax in axes.flat: ax.axis("off")
            bar=fig.colorbar(view,ax=axes[:,2],shrink=.74)
            bar.set_label("Disparity (px)", fontsize=13.5)
            bar.ax.tick_params(labelsize=11.5)
            fig.savefig(OUT/"comparison.png",dpi=190);plt.close(fig)
        plot_error(name, imgs[0], raw, filtered, gt)
    with (OUT/"scores.csv").open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    means={m:{k:float(np.mean([r[k] for r in rows if r["method"]==m])) for k in ("mae","bad2","coverage","good2","ms")} for m in METHODS}
    result=dict(dev=DEV,held_out=EVAL,settings=selected,sweep=sweep,means=means,rows=rows,
                opencv=cv2.__version__,numpy=np.__version__,platform=platform.platform())
    (OUT/"experiment.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(dict(settings=selected,means=means),indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--download-only", action="store_true")
    if parser.parse_args().download_only: prepare()
    else: run()

