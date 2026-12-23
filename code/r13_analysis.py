"""R13 (reviewer_protocol.md): commissioned whole-radiograph inspection. Reads r13/ft/*.npz (fine-tuned fold models: test scan windows
and calibration windows), sets the threshold on the calibration radiographs, and evaluates POD (mm), a90, false indications per
100 mm and film detection on the 143 scanned test films of R12, with raw and consensus decision rules.
Writes r13/r13_summary.json."""
import json, math, os, sys
import numpy as np
from scipy import ndimage
sys.argv = [sys.argv[0]]
# geometry of the test scan and the POD machinery are taken from r12_analysis.py (identical definitions)
src = open("r12_analysis.py").read()
cut = src.index("# ------------------------------------------------------------------ conformal thresholds")
exec(compile(src[:cut], "r12_analysis_geometry", "exec"))        # defines G, ann_free, TG, d_mm, film_of, cls_of, LEN100, pod(), hits_of, false_ind, FIDS
STEPPX = 113
MODELS3 = ["prismr+paug", "resnet18", "resnet18+paug"]
TH = [round(x, 2) for x in np.arange(0.05, 0.951, 0.05)] + [0.97, 0.99]
C = np.load("r13/cal_windows.npz"); CG = C["geo"]; CF = C["film"]; CFREE = C["annfree"]
cols = json.load(open("r13/cal_weld_cols.json")); CAL100 = sum(cols.values()) * STEPPX * S_MM / 100.0


def neighbour_ok(score_flag, geo, film):
    """consensus: keep a flagged window only if one of its 8 grid neighbours in the same film is flagged."""
    out = np.zeros_like(score_flag)
    for f in np.unique(film):
        k = np.where(film == f)[0]
        gx = geo[k, 0] // STEPPX; gy = geo[k, 1] // STEPPX
        A = np.zeros((gy.max() + 2, gx.max() + 2), bool); A[gy, gx] = score_flag[k]
        nb = ndimage.convolve(A.astype(int), np.ones((3, 3), int), mode="constant") - A.astype(int)
        out[k] = score_flag[k] & (nb[gy, gx] > 0)
    return out


def cal_fi(flag):
    n = 0
    for f in np.unique(CF):
        k = np.where((CF == f) & flag & CFREE)[0]
        if not len(k): continue
        gx = CG[k, 0] // STEPPX; gy = CG[k, 1] // STEPPX; A = np.zeros((gy.max() + 2, gx.max() + 2), bool); A[gy, gx] = True
        n += ndimage.label(A, structure=np.ones((3, 3)))[1]
    return n / CAL100


TG_GEO = np.c_[G[:, 1], G[:, 2]]; TG_FILM = G[:, 0]


def flags_test(score, t, rule):
    f = score >= t
    return neighbour_ok(f, TG_GEO, TG_FILM) if rule == "cons" else f


def flags_cal(score, t, rule):
    f = score >= t
    return neighbour_ok(f, CG, CF) if rule == "cons" else f


def high_branch_threshold(fis, limit):
    """smallest grid t with fi <= limit for t and all larger grid values."""
    ok = [i for i in range(len(TH)) if all(x <= limit for x in fis[i:])]
    return TH[ok[0]] if ok else None


OUT = {"n_cal_windows": int(len(CG)), "n_cal_films": len(cols), "cal_weld_m": CAL100 / 10, "thresholds": TH, "fits": {}, "curves": {}, "cmp": {}}
BOOTS = {}
for m in MODELS3:
    for b in (5, 20):
        for arm in ("T", "S"):
            fs = [f"r13/ft/{m}_f{f}_b{b}_{arm}.npz" for f in range(5)]
            if not all(os.path.exists(x) for x in fs): print("missing", m, b, arm); continue
            Z = [np.load(x) for x in fs]
            st = np.mean([1 - z["test"].astype(np.float32)[:, 0] for z in Z], 0)
            sc = np.mean([1 - z["cal"].astype(np.float32)[:, 0] for z in Z], 0)
            for rule in ("raw", "cons"):
                key = f"{m}|b{b}|{arm}|{rule}"
                cal = [cal_fi(flags_cal(sc, t, rule)) for t in TH]
                cur = []
                for t in TH:
                    fl = flags_test(st, t, rule); h = hits_of(fl)
                    cur.append(dict(t=t, pod=float(h.mean()), fi100=false_ind(fl) / LEN100, fcr=float(fl[ann_free].mean()), cal_fi100=cal[TH.index(t)]))
                OUT["curves"][key] = cur
                t0 = high_branch_threshold(cal, 1.0)
                if t0 is None: OUT["fits"][key] = dict(t=None); continue
                fl = flags_test(st, t0, rule); h = hits_of(fl)
                r = pod(h); BOOTS[key] = r.pop("a90_boot")
                film = float(np.mean([h[film_of == fid].max() for fid in np.unique(film_of)]))
                r.update(t=t0, fi100=false_ind(fl) / LEN100, fcr=float(fl[ann_free].mean()), film_det=film, cal_fi100=cal[TH.index(t0)], hits=h.tolist())
                # descriptive curve points on the test films at 0.25 / 0.5 / 1.0 false indications per 100 mm (high-threshold branch)
                fis = [c["fi100"] for c in cur]
                for lim in (0.25, 0.5, 1.0):
                    tl = high_branch_threshold(fis, lim)
                    r[f"pod_at_{lim}"] = None if tl is None else cur[TH.index(tl)]["pod"]
                OUT["fits"][key] = r
                print(key, "t", t0, "POD", round(r["pod_all"] * 100, 1), "a90", r["a90"], "FI/100mm", round(r["fi100"], 2), "FCR", round(r["fcr"] * 100, 1),
                      "film", round(film * 100, 1), "cal FI", round(r["cal_fi100"], 2), flush=True)

# bootstrap comparisons of defect-level POD (film clusters) at the calibrated operating point
rad = np.unique(film_of); idx = {r_: np.where(film_of == r_)[0] for r_ in rad}
br = np.random.default_rng(1); BI = [np.concatenate([idx[r_] for r_ in br.choice(rad, len(rad))]) for _ in range(2000)]


def podiff(a, b):
    ha, hb = np.array(OUT["fits"][a]["hits"]), np.array(OUT["fits"][b]["hits"])
    d = np.array([ha[i].mean() - hb[i].mean() for i in BI])
    return dict(d=float(ha.mean() - hb.mean()), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)))


for b in (5, 20):
    for rule in ("raw", "cons"):
        P = f"prismr+paug|b{b}|S|{rule}"
        if P not in OUT["fits"] or "hits" not in OUT["fits"][P]: continue
        for other in (f"prismr+paug|b{b}|T|{rule}", f"resnet18|b{b}|S|{rule}", f"resnet18+paug|b{b}|S|{rule}"):
            if other in OUT["fits"] and "hits" in OUT["fits"][other]: OUT["cmp"][f"{P} - {other}"] = podiff(P, other)
for k in OUT["fits"]: OUT["fits"][k].pop("hits", None)
Y = json.load(open("r12/r12_summary.json"))["fits"]["yolo11l_seg|supervised|det"]
OUT["yolo"] = {k: Y[k] for k in ("pod_all", "fi100", "film_det", "a90", "a90_95", "pod_cls")}
json.dump(OUT, open("r13/r13_summary.json", "w"), indent=1, default=lambda o: None if (isinstance(o, float) and not np.isfinite(o)) else (o.item() if hasattr(o, "item") else o))
for k, v in OUT["cmp"].items(): print(k, {kk: round(vv * 100, 1) for kk, vv in v.items()})
