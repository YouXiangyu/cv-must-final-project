import numpy as np,csv,json
from improve import NEW, checked
from stereo import DEV, EVAL, OUT, cv2, predict, scene
summary=json.loads((OUT/"optimized/summary.json").read_text()); print("tolerance",summary['tolerance'])
rows=[]
for name in EVAL+NEW:
    imgs,g,c,gt=scene(name)
    a=predict(g,c,"SGBM+LR",3,1)
    b=np.load(OUT/"optimized"/f"{name}_disparity.npy")
    ref=np.isfinite(gt)&(gt>0)
    both=ref & np.isfinite(a)&np.isfinite(b)
    row=dict(scene=name,original=float(abs(a[both]-gt[both]).mean()),optimized=float(abs(b[both]-gt[both]).mean()),shared=int(both.sum()))
    rows.append(row)
    print(row)
with (OUT/"optimized/common_pixels.csv").open("w",newline="") as file:
    w=csv.DictWriter(file,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for subset in [rows[:4],rows[4:]]:
    print([np.mean([r[k] for r in subset]) for k in ("original","optimized")])
l=np.random.default_rng(460).integers(0,256,(96,240),dtype=np.uint8)
r=l.copy();r[:,:-12]=l[:,12:]
pair=[cv2.cvtColor(i,cv2.COLOR_GRAY2RGB) for i in (l,r)]
p=checked(pair,{"ndisp":"32"},summary['settings'],summary['tolerance'])
assert np.nanmean(abs(p[12:-12,40:-40]-12))<.15
assert np.all((np.arange(p.shape[1])[None,:]-p)[np.isfinite(p)]>=0)
for name in ("Motorcycle","Jadeplant"):
    file=OUT/"optimized"/f"{name}.ply"
    z=np.load(OUT/"optimized"/f"{name}_depth_m.npy")
    assert f"element vertex {np.isfinite(z).sum()}\n".encode() in file.read_bytes()[:512]
    print(name,np.isfinite(z).sum())
