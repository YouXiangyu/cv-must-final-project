"""Reproduce the Middlebury quarter-resolution stereo experiment."""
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
DEV = ("Adirondack", "Piano")
EVAL = ("Motorcycle", "Pipes", "Playroom", "Recycle")
ARCHIVES = {
    "MiddEval3-data-Q.zip": "a1411f283b523541e0d2e8b3a1dd6618974a0e539aea0122490791a041fffc09",
    "MiddEval3-GT0-Q.zip": "489b6a4015951a3c865aa54c0f37dcb648b5d0efad8019264e22499cef35ca45",
}
METHODS = ("BM", "SGBM", "SGBM+LR")


def prepare():
    DATA.mkdir(exist_ok=True)
    for name, expected in ARCHIVES.items():
        path = DATA / name
        if not path.exists():
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve("https://vision.middlebury.edu/stereo/submit3/zip/" + name, tmp)
            if hashlib.sha256(tmp.read_bytes()).hexdigest() != expected:
                raise ValueError("Unexpected archive checksum: " + name)
            tmp.replace(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Unexpected archive checksum: " + name)


def pfm(raw):
    stream = io.BytesIO(raw)
    assert stream.readline().strip() == b"Pf"
    w, h = map(int, stream.readline().split())
    scale = float(stream.readline().strip())
    a = np.frombuffer(stream.read(), dtype="<f4" if scale < 0 else ">f4")
    # Middlebury stores pixel disparities directly; the sign selects endian.
    return np.flipud(a.reshape(h, w)).copy()


def scene(name):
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
    if kind == "BM":
        matcher = cv2.StereoBM_create(ndisp, block)
        matcher.setUniquenessRatio(5)
        matcher.setTextureThreshold(0)
    else:
        matcher = cv2.StereoSGBM_create(minDisparity=0, numDisparities=ndisp, blockSize=block,
            P1=8*block**2, P2=32*block**2, uniquenessRatio=5, speckleWindowSize=0,
            disp12MaxDiff=255, mode=cv2.STEREO_SGBM_MODE_SGBM)
    values = matcher.compute(left, right).astype(np.float32) / 16
    values[values <= 0] = np.nan
    return values


def predict(gray, calib, method, block, tolerance=1):
    left, right = gray
    ndisp = 16 * math.ceil(int(calib["ndisp"]) / 16)
    d = disparity(left, right, ndisp, block, method)
    if method == "SGBM+LR":
        # Mirror both views to keep right-to-left disparity positive.
        dr = disparity(right[:, ::-1].copy(), left[:, ::-1].copy(), ndisp, block, "SGBM")[:, ::-1]
        y, x = np.indices(d.shape)
        xr = np.rint(x - np.nan_to_num(d)).astype(int)
        inside = (xr >= 0) & (xr < d.shape[1])
        consistent = np.abs(d - dr[y, xr.clip(0, d.shape[1]-1)]) <= tolerance
        d[~(inside & consistent)] = np.nan
    return d


def metrics(d, gt):
    reference = np.isfinite(gt) & (gt > 0)
    kept = reference & np.isfinite(d)
    errors = np.abs(d[kept] - gt[kept])
    return dict(mae=float(errors.mean()), bad2=100*float((errors > 2).mean()),
                coverage=100*int(kept.sum())/int(reference.sum()),
                good2=100*int((errors <= 2).sum())/int(reference.sum()))


def tune(dev):
    records = []
    selected = {}
    for method, sizes in [("BM", [5, 9, 15]), ("SGBM", [3, 5, 7])]:
        scores = []
        for size in sizes:
            rows = [metrics(predict(gray, c, method, size), gt) for _, gray, c, gt in dev]
            value = float(np.mean([r["good2"] for r in rows]))
            scores.append(value)
            records.append(dict(method=method, block=size, good2=value))
        selected[method] = sizes[int(np.argmax(scores))]
    # Select lowest development MAE subject to retaining 85% of raw coverage.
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


def make_cloud(name, rgb, d, c, output=OUT):
    K = np.array([row.split() for row in c["cam0"].strip("[]").split(";")], float)
    y, x = np.indices(d.shape)
    z = K[0,0] * float(c["baseline"]) / (d + float(c["doffs"])) / 1000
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
        sample = points[::10]
        fig = plt.figure(figsize=(7,4.2),layout="constrained")
        ax = fig.add_subplot(projection="3d")
        ax.scatter(sample[:,0],sample[:,2],-sample[:,1],s=.7,c=colors[::10]/255.,depthshade=False)
        ax.set(xlabel="X (m)",ylabel="Z / depth (m)",zlabel="Up (m)")
        ax.set_box_aspect(np.maximum(np.ptp(sample,axis=0)[[0,2,1]],.01))
        ax.view_init(13,-67)
        fig.savefig(output/"cloud.png",dpi=175)
        frames=[]
        for az in list(range(-83,-42,4))+list(range(-43,-82,-4)):
            ax.view_init(13,az)
            fig.canvas.draw()
            frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy()))
        frames[0].save(output/"cloud_rotation.gif",save_all=True,append_images=frames[1:],duration=140,loop=0)
        plt.close(fig)
    return len(points)


def run():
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
            fig,axes=plt.subplots(2,3,figsize=(10,4.9),layout="constrained")
            axes[0,0].imshow(imgs[0]); axes[0,0].set_title("Left view")
            axes[0,1].imshow(imgs[1]); axes[0,1].set_title("Right view")
            cm=plt.get_cmap("viridis").with_extremes(bad="#ddd")
            for ax,values,label in zip([axes[0,2],*axes[1]], [reference,*predictions.values()],["Ground truth",*METHODS]):
                view=ax.imshow(values,cmap=cm,vmin=0,vmax=int(c["ndisp"]))
                ax.set_title(label)
            for ax in axes.flat: ax.axis("off")
            fig.colorbar(view,ax=axes[:,2],shrink=.7,label="Disparity (px)")
            fig.savefig(OUT/"comparison.png",dpi=180);plt.close(fig)
        fig,axes=plt.subplots(1,3,figsize=(9.2,2.6),layout="constrained")
        axes[0].imshow(imgs[0]);axes[0].set_title(name)
        for ax,values,label in zip(axes[1:],[raw,filtered],["SGBM","After consistency check"]):
            error=np.where(np.isfinite(gt)&(gt>0),np.abs(values-gt),np.nan)
            v=ax.imshow(error,cmap=plt.get_cmap("magma").with_extremes(bad="#cfcfcf"),vmin=0,vmax=5)
            ax.set_title(label)
        for ax in axes:ax.axis("off")
        fig.colorbar(v,ax=axes[-1],label="Error (px), capped at 5")
        fig.savefig(OUT/f"{name}_error.png",dpi=160);plt.close(fig)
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

