"""Development-only selection and frozen evaluation on two disjoint scene groups."""
import csv
import itertools
import json
import math
import time
import numpy as np
import cv2
from stereo import DEV, EVAL, OUT, prepare, scene, predict, metrics, make_cloud, plt, slide_disparities

NEW = ("ArtL", "Jadeplant", "Playtable", "Shelves", "Teddy", "Vintage")
FIELDS = ("mae", "bad2", "coverage", "good2", "ms", "depth_mae_cm")


def match(images, calib, color, pad, block):
    """One three-way SGBM pass, including its internal consistency check."""
    a,b = images
    n = 16 * math.ceil(int(calib["ndisp"])/16)
    channels = 3 if color else 1
    if not color:
        a,b = [cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in images]
    border = n if pad else 0
    if border:
        a,b = [cv2.copyMakeBorder(im,0,0,border,0,cv2.BORDER_REPLICATE) for im in (a,b)]
    engine=cv2.StereoSGBM_create(0,n,block,8*channels*block**2,32*channels*block**2,
                                 disp12MaxDiff=1,preFilterCap=31,uniquenessRatio=5,
                                 speckleWindowSize=50,speckleRange=1,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    disp=engine.compute(a,b)[:,border:].astype("float32")/16
    disp[(disp<=0)|(np.arange(disp.shape[1])[None,:]-disp<0)]=np.nan
    return disp


def checked(images, calib, settings, tolerance):
    d = match(images, calib, **settings)
    opposite = [np.ascontiguousarray(im[:, ::-1]) for im in reversed(images)]
    dr = match(opposite, calib, **settings)[:, ::-1]
    y,x = np.indices(d.shape)
    xr = np.rint(x - np.nan_to_num(d)).astype(int)
    ok = (xr>=0) & (xr<d.shape[1])
    reverse = dr[y,xr.clip(0,d.shape[1]-1)]
    d[~(ok & (np.abs(d-reverse)<=tolerance))] = np.nan
    return d


def plot_pair(base, d, gt, c, output):
    slide_disparities(output / "Motorcycle_before_after.png", [("Original LR", base),
                      ("Optimized LR", d)], int(c["ndisp"]))
    fig,axes=plt.subplots(2,2,figsize=(8,4.8),layout="constrained")
    valid=np.isfinite(gt)&(gt>0)
    for ax,arr,label in zip(axes.flat,[base,d,np.where(valid,abs(base-gt),np.nan),np.where(valid,abs(d-gt),np.nan)],
                           ["Original: LR-checked","Optimized: three-way + LR","Original absolute error (px)","Optimized absolute error (px)"]):
        err="error" in label
        v=ax.imshow(arr,cmap=plt.get_cmap("magma" if err else "viridis").with_extremes(bad="#ccc"),vmin=0,vmax=5 if err else int(c["ndisp"]))
        ax.set_title(label,fontsize=10);ax.axis("off")
        fig.colorbar(v,ax=ax,shrink=.75)
    fig.savefig(output/"paired.png",dpi=190);plt.close(fig)


def run():
    prepare()
    cv2.setNumThreads(1)
    opts=list(itertools.product((False,True),(False,True),(3,5)))
    dev=[scene(n) for n in DEV]
    sweep=[]
    for color,pad,block in opts:
        vals=[metrics(match(img,c,color,pad,block),gt) for img,_,c,gt in dev]
        sweep.append(dict(color=color,pad=pad,block=block,good2=np.mean([x["good2"] for x in vals]),mae=np.mean([x["mae"] for x in vals])))
    choice=max(sweep,key=lambda s:s["good2"])
    tuned={k:choice[k] for k in ("color","pad","block")}
    thresholds=(0.5,1.,2.)
    checked_sweep=[]
    target=np.mean([metrics(predict(gray,c,"SGBM+LR",3,1),gt)["coverage"] for _,gray,c,gt in dev])
    for t in thresholds:
        vals=[metrics(checked(img,c,tuned,t),gt) for img,_,c,gt in dev]
        checked_sweep.append(dict(t=t,coverage=np.mean([v["coverage"] for v in vals]),
                                  mae=np.mean([v["mae"] for v in vals])))
    feasible=[r for r in checked_sweep if r["coverage"]>=target]
    tol=(min(feasible,key=lambda r:r["mae"]) if feasible else max(checked_sweep,key=lambda r:r["coverage"]))["t"]
    output=OUT/"optimized"
    output.mkdir(exist_ok=True)
    rows=[]
    for name in EVAL+NEW:
        imgs,gray,c,gt=scene(name)
        for method in ("SGBM","SGBM+LR","Selected","Selected+LR"):
            def compute():
                if method=="Selected+LR":
                    return checked(imgs,c,tuned,tol)
                if method=="Selected":
                    return match(imgs,c,**tuned)
                return predict(gray,c,method,3,1)
            d=compute()
            times=[]
            for _ in range(5):
                start=time.perf_counter()
                compute()
                times.append(1000*(time.perf_counter()-start))
            row=metrics(d,gt)
            ok=np.isfinite(gt)&(gt>0)&np.isfinite(d)
            f=float(c["cam0"].strip("[]").split()[0])
            offset=float(c["doffs"])
            depth_scale=f*float(c["baseline"])/10
            row["depth_mae_cm"]=float(np.mean(np.abs(depth_scale/(d[ok]+offset)-depth_scale/(gt[ok]+offset))))
            rows.append(dict(group="original" if name in EVAL else "fresh",scene=name,method=method,ms=float(np.median(times)),**row))
            if method=="Selected+LR":
                np.save(output/f"{name}_disparity.npy",d)
                if name in ("Motorcycle","Jadeplant"):
                    make_cloud(name,imgs[0],d,c,output=output,
                               right_image=imgs[1] if name=="Motorcycle" else None)
            if name=="Motorcycle":
                if method=="SGBM+LR": base=d.copy()
                if method=="Selected+LR":
                    plot_pair(base, d, gt, c, output)
    means={group:{m:{k:float(np.mean([r[k] for r in rows if r["method"]==m and r["group"]==group])) for k in FIELDS}
                  for m in ("SGBM","SGBM+LR","Selected","Selected+LR")} for group in ("original","fresh")}
    (output/"summary.json").write_text(json.dumps(dict(settings=tuned,sweep=sweep,lr_sweep=checked_sweep,tolerance=tol,baseline_dev_coverage=target,means=means),indent=2))
    with (output/"scores.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps(dict(settings=tuned,means=means),indent=2))


if __name__=="__main__":
    run()

