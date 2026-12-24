"""Operating curve of the supervised YOLO11l-seg reference (descriptive addition to R12/R13, written 2026-12-24 after the
pre-registered analyses): defect-level POD and false indications per 100 mm of weld when the detection score threshold is
swept over the exported range (detections were exported with score >= 0.05). The pre-registered operating point (score 0.25)
must reproduce r12_summary.json. Geometry, hit and false-indication definitions are those of r12_analysis.py.
Writes r12/yolo_curve.json."""
import json, sys
import numpy as np
from PIL import Image
from scipy import ndimage
sys.argv = [sys.argv[0]]
src = open("r12_analysis.py").read()
cut = src.index("# ------------------------------------------------------------------ conformal thresholds")
exec(compile(src[:cut], "r12_analysis_geometry", "exec"))
a = src.index("def rle_decode"); b = src.index("key2fi = ")
exec(compile(src[a:b], "rle", "exec"))

TH = [0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70, 0.80, 0.90]
key2fi = {films[fi]["key"]: fi for fi in FIDS}
det = {fi: [] for fi in FIDS}
for line in open(YOLO):
    r = json.loads(line); fi = key2fi.get(r["stem"])
    if fi is None: continue
    x0, y0, x1, y1 = r["xyxy_original"]
    for dd in r["detections"]:
        mk = rle_decode(dd["rle"]["counts"], dd["rle"]["size"])
        mk = np.asarray(Image.fromarray(mk * 255).resize((x1 - x0, y1 - y0), Image.NEAREST)) > 0
        det[fi].append((x0, y0, mk, dd["score"]))
tmax = np.zeros(len(TG)); fi_counts = np.zeros(len(TH))
for fi in FIDS:
    f = films[fi]; Hd, Wd = f["H"], f["W"]; Smap = np.zeros((Hd, Wd), np.float32)
    for x0, y0, mk, sc in det[fi]:
        sub = Smap[y0:y0 + mk.shape[0], x0:x0 + mk.shape[1]]; m = mk[:sub.shape[0], :sub.shape[1]]
        sub[m] = np.maximum(sub[m], sc)
    for i, t in enumerate(TG):
        if t["film"] != fi: continue
        tm, tx, ty = sys._masks[targets.index(t)]
        v = Smap[ty:ty + tm.shape[0], tx:tx + tm.shape[1]][tm]
        tmax[i] = float(v.max()) if v.size else 0.0
    small = Smap[::2, ::2]; ann = sys._anyann[fi]
    for j, th in enumerate(TH):
        lab, n = ndimage.label(small >= th, structure=np.ones((3, 3)))
        if n:
            touched = set(np.unique(lab[ann[:lab.shape[0], :lab.shape[1]] & (lab > 0)]).tolist())
            fi_counts[j] += n - len(touched - {0})
curve = []
for j, th in enumerate(TH):
    h = (tmax >= th).astype(float)
    curve.append(dict(t=th, pod=float(h.mean()), fi100=float(fi_counts[j] / LEN100),
                      pod_cls={c: float(h[np.array([t["cls"] for t in TG]) == k].mean()) for c, k in (("PO", 1), ("LP", 2), ("CR", 3))}))
    print(th, round(h.mean() * 100, 1), round(fi_counts[j] / LEN100, 3))
R = json.load(open("r12/r12_summary.json"))["fits"]["yolo11l_seg|supervised|det"]
c25 = [c for c in curve if c["t"] == 0.25][0]
print("check at 0.25: POD", c25["pod"], "vs", R["pod_all"], "| FI", c25["fi100"], "vs", R["fi100"])
assert abs(c25["pod"] - R["pod_all"]) < 1e-9 and abs(c25["fi100"] - R["fi100"]) < 1e-9
json.dump(dict(thresholds=TH, curve=curve, note="descriptive; pre-registered operating point is t=0.25"), open("r12/yolo_curve.json", "w"), indent=1)
