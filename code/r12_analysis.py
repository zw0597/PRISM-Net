"""R12 (reviewer_protocol.md): defect-level POD in millimetres from whole-radiograph scanning, false indications per 100 mm of weld,
film-level detection, operating curve with a commissioning threshold from 25 labelled radiographs, and the YOLO11l-seg reference.
Inputs: r12/films.json, r12/scan_tiles.npz, r12/scan_probs.npz, swrd/swrd_probs_r9.npz, WeldSAGE host-3 predictions.
Writes r12/r12_summary.json and r12/r12_targets.json."""
import json, math, os, sys
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ANN = os.environ.get("SWRD_ANN", "data/swrd_annotations/") + "labels/"
YOLO = os.environ.get("YOLO_PRED", "data/yolo11l_seg_predictions.jsonl")
S_MM, S_LO, S_HI = 0.043, 0.0415, 0.0460
T, H, STEP = 227, 113, 113
TGT = {"气孔": 1, "未焊透": 2, "裂纹": 3}
ND = 0
CFG = json.load(open("paper_cfg.json")); MODELS = CFG["main"] + CFG["paug_baselines"]
films = json.load(open("r12/films.json"))
G = np.load("r12/scan_tiles.npz")["geo"]; PS = np.load("r12/scan_probs.npz")
FIDS = sorted(set(G[:, 0].tolist()))

# ------------------------------------------------------------------ geometry: targets, coverage, annotation overlap, weld length
targets, cover, ann_free, weld_mm = [], {}, np.zeros(len(G), bool), {}
for fi in FIDS:
    f = films[fi]; d = json.load(open(ANN + f["stem"] + ".json")); Wd, Hd = f["W"], f["H"]
    z = np.load(f"r12/films/{f['key']}.npz"); weld = z["weld"]
    ys, xs = np.nonzero(weld[::4, ::4]); P = np.c_[xs, ys].astype(float) * 4; P -= P.mean(0)
    ax = np.linalg.svd(P, full_matrices=False)[2][0]; proj = P @ ax; weld_mm[fi] = float((proj.max() - proj.min()) * S_MM)
    anyann = np.zeros((Hd, Wd), bool)
    k = np.where(G[:, 0] == fi)[0]
    for s in d["shapes"]:
        if s["label"] == "焊缝" or s.get("shape_type", "polygon") != "polygon" or len(s["points"]) < 3: continue
        m = Image.new("L", (Wd, Hd), 0); ImageDraw.Draw(m).polygon([tuple(p) for p in s["points"]], fill=1); m = np.asarray(m, bool)
        anyann |= m
        if s["label"] in TGT:
            A = int(m.sum())
            if A == 0: continue
            ii = ndimage.find_objects(m.astype(np.uint8))[0]
            cov = []
            for j in k:
                _, cx, cy = G[j]; x0, y0 = cx - H, cy - H
                if x0 >= ii[1].stop or x0 + T <= ii[1].start or y0 >= ii[0].stop or y0 + T <= ii[0].start: continue
                ov = int(m[y0:y0 + T, x0:x0 + T].sum())
                if ov >= 0.5 * A or ov >= 0.25 * T * T: cov.append(int(j))
            targets.append(dict(film=fi, cls=TGT[s["label"]], area=A, d_px=2 * math.sqrt(A / math.pi), cover=cov, mask_bbox=[ii[1].start, ii[0].start, ii[1].stop, ii[0].stop]))
            if not hasattr(sys, "_masks"): sys._masks = {}
            sys._masks[len(targets) - 1] = (m[ii], ii[1].start, ii[0].start)
    for j in k:
        _, cx, cy = G[j]; ann_free[j] = not anyann[cy - H:cy - H + T, cx - H:cx - H + T].any()
    sys.__dict__.setdefault("_anyann", {})[fi] = anyann[::2, ::2].copy()
TG = [t for t in targets if t["cover"]]
print("targets", len(targets), "covered by >=1 scan tile", len(TG), "films", len(FIDS), "weld length m", round(sum(weld_mm.values()) / 1000, 2), flush=True)
d_mm = np.array([t["d_px"] * S_MM for t in TG]); film_of = np.array([t["film"] for t in TG]); cls_of = np.array([t["cls"] for t in TG])
LEN100 = sum(weld_mm.values()) / 100.0

# ------------------------------------------------------------------ hits, false indications
GRID = {j: (G[j, 1] // STEP, G[j, 2] // STEP) for j in range(len(G))}


def false_ind(flag):                       # flag: bool per scan tile -> number of 8-connected groups of annotation-free flagged tiles
    n = 0
    for fi in FIDS:
        k = np.where((G[:, 0] == fi) & flag & ann_free)[0]
        if not len(k): continue
        gx = G[k, 1] // STEP; gy = G[k, 2] // STEP; A = np.zeros((gy.max() + 2, gx.max() + 2), bool); A[gy, gx] = True
        n += ndimage.label(A, structure=np.ones((3, 3)))[1]
    return n


def hits_of(flag):
    return np.array([float(flag[t["cover"]].any()) for t in TG])


def eval_flags(flags):                    # list of bool arrays (fold models / draws) -> fractional hits, FI/100 mm, tile FCR, film detection
    h = np.mean([hits_of(f) for f in flags], 0)
    fi = np.mean([false_ind(f) for f in flags]) / LEN100
    fcr = float(np.mean([f[ann_free].mean() for f in flags]))
    film = {}
    for f_ in flags:
        hh = hits_of(f_)
        for fid in set(film_of.tolist()): film.setdefault(fid, []).append(float(hh[film_of == fid].max()))
    return h, fi, fcr, float(np.mean([np.mean(v) for v in film.values()]))


# ------------------------------------------------------------------ POD fit (as pod_analysis.py), sizes in mm
def fit(x, y, it=50):
    X = np.c_[np.ones_like(x), x]; b = np.zeros(2)
    for _ in range(it):
        p = 1 / (1 + np.exp(-(X @ b))); W = p * (1 - p) + 1e-12
        try: step = np.linalg.solve(X.T @ (X * W[:, None]), X.T @ (y - p))
        except np.linalg.LinAlgError: return None
        b = b + step
        if np.abs(step).max() < 1e-9: break
    return b


AMAX = float(d_mm.max()); AMIN = float(d_mm.min()); GR = np.exp(np.linspace(math.log(AMIN), math.log(AMAX), 60))


def a90(b):
    if b is None or b[1] <= 0: return np.inf
    la = (math.log(9) - b[0]) / b[1]; return math.exp(la) if la <= math.log(AMAX) else np.inf


rad = np.unique(film_of); idx = {r: np.where(film_of == r)[0] for r in rad}
br = np.random.default_rng(0); BOOT = [np.concatenate([idx[r] for r in br.choice(rad, len(rad))]) for _ in range(2000)]
lnd = np.log(d_mm)


def pod(h):
    b = fit(lnd, h); a = a90(b); ab = np.array([a90(fit(lnd[i], h[i])) for i in BOOT])
    cur = np.array([1 / (1 + np.exp(-(x[0] + x[1] * np.log(GR)))) for x in (fit(lnd[i], h[i]) for i in BOOT) if x is not None])
    fin = ab[np.isfinite(ab) & (ab >= AMIN) & (ab <= AMAX)]
    a_ok = a if (np.isfinite(a) and AMIN <= a <= AMAX) else None
    return dict(b=None if b is None else b.tolist(), a90=a if a_ok else None, a90_raw=float(a), a90_95=float(np.percentile(fin, 95)) if len(fin) else None,
                share_reached=float(len(fin) / len(ab)), a90_boot=np.where(np.isfinite(ab) & (ab >= AMIN) & (ab <= AMAX), ab, np.nan), pod_all=float(h.mean()),
                pod_cls={c: float(h[cls_of == c].mean()) for c in (1, 2, 3)}, curve=None if b is None else (1 / (1 + np.exp(-(b[0] + b[1] * np.log(GR))))).tolist(),
                lo=np.percentile(cur, 2.5, 0).tolist(), hi=np.percentile(cur, 97.5, 0).tolist())


# ------------------------------------------------------------------ conformal thresholds (R11 draws)
SW = np.load("swrd/swrd_tiles80.npz"); YS, IMG = SW["y"], SW["img"]
SP = json.load(open("swrd/swrd_split.json")); POOL = np.array(SP["pool"])
rng = np.random.default_rng(0); DRAWS = {n: [rng.choice(POOL, n, replace=False) for _ in range(200)] for n in [25, 50, 100, 200]}
P9 = np.load("swrd/swrd_probs_r9.npz")


def qhat(p, y, eps=0.10):
    n = len(y); s = 1 - p[np.arange(n), y]
    return np.quantile(s, min(1.0, math.ceil((n + 1) * (1 - eps)) / n), method="higher")


OUT = {"n_films": len(FIDS), "n_targets_all": len(targets), "n_targets": len(TG), "n_tiles": int(len(G)), "n_tiles_annfree": int(ann_free.sum()),
       "weld_length_m": sum(weld_mm.values()) / 1000, "d_mm_range": [AMIN, AMAX], "d_mm_quartiles": np.percentile(d_mm, [25, 50, 75]).tolist(),
       "n_by_class": {c: int((cls_of == c).sum()) for c in (1, 2, 3)}, "scale": [S_MM, S_LO, S_HI], "grid": GR.tolist(), "fits": {}, "cmp": {}}
FITS = {}
for m in MODELS:
    for cond in ("frozen", "caa"):
        P = PS[f"{m}|{cond}"].astype(np.float32)
        h, fi, fcr, film = eval_flags([p.argmax(1) != ND for p in P])
        FITS[(m, cond, "H1")] = dict(pod(h), fi100=fi, fcr=fcr, film_det=film)
    print(m, {c: (FITS[(m, c, 'H1')]['a90'], round(FITS[(m, c, 'H1')]['fi100'], 2)) for c in ("frozen", "caa")}, flush=True)
for m in ("prismr+paug", "resnet18", "vgg11_bn"):
    for cond in ("frozen", "caa"):
        P = PS[f"{m}|{cond}"].astype(np.float32); Pc = P9[f"{m}|caa"] if cond == "caa" else np.load("swrd/swrd_probs.npz")[m]
        flags = []
        for dr in DRAWS[25]:
            c = np.isin(IMG, dr)
            for f in range(5):
                q = qhat(Pc[f][c], YS[c]); sets = P[f] >= 1 - q
                flags.append(~(sets[:, ND] & (sets.sum(1) == 1)))
        h, fi, fcr, film = eval_flags(flags[::5])           # 200 flag sets (40 draws x 5 folds) to bound the run time
        FITS[(m, cond, "H2")] = dict(pod(h), fi100=fi, fcr=fcr, film_det=film)
        print(m, cond, "H2", FITS[(m, cond, "H2")]["a90"], round(fi, 2), flush=True)

# ------------------------------------------------------------------ operating curve and commissioning threshold (25 labelled radiographs)
TH = np.round(np.arange(0.05, 0.951, 0.05), 2); OC = {}
for m in ("prismr+paug", "resnet18", "vgg11_bn"):
    P = PS[f"{m}|caa"].astype(np.float32); cur = []
    for t in TH:
        h, fi, fcr, film = eval_flags([(1 - p[:, ND]) >= t for p in P]); cur.append(dict(t=float(t), pod=float(h.mean()), fi100=fi, fcr=fcr))
    tsel = []
    for dr in DRAWS[25]:
        c = np.isin(IMG, dr) & (YS == 0)
        for f in range(5):
            r = 1 - P9[f"{m}|caa"][f][c][:, ND]; ok = [t for t in TH if (r >= t).mean() <= 0.10]
            tsel.append(min(ok) if ok else 1.0)
    tsel = np.array(tsel).reshape(200, 5)
    flags = [(1 - PS[f"{m}|caa"][f].astype(np.float32)[:, ND]) >= tsel[d, f] for d in range(0, 200, 5) for f in range(5)]
    h, fi, fcr, film = eval_flags(flags)
    FITS[(m, "caa", "commission")] = dict(pod(h), fi100=fi, fcr=fcr, film_det=film, t_median=float(np.median(tsel)))
    OC[m] = cur
    print(m, "commission t", float(np.median(tsel)), "a90", FITS[(m, 'caa', 'commission')]['a90'], "fi100", round(fi, 2), flush=True)


# ------------------------------------------------------------------ YOLO11l-seg reference (WeldSAGE host 3)
def rle_decode(counts, size):
    if isinstance(counts, list): cnt = counts
    else:
        cnt, p, s = [], 0, counts
        while p < len(s):
            x, k, more = 0, 0, 1
            while more:
                c = ord(s[p]) - 48; x |= (c & 0x1f) << 5 * k; more = c & 0x20; p += 1; k += 1
                if not more and (c & 0x10): x |= -1 << 5 * k
            if len(cnt) > 2: x += cnt[-2]
            cnt.append(x)
    h, w = size; flat = np.zeros(h * w, np.uint8); pos, v = 0, 0
    for c in cnt:
        flat[pos:pos + c] = v; pos += c; v ^= 1
    return flat.reshape((w, h)).T


key2fi = {films[fi]["key"]: fi for fi in FIDS}
det = {fi: [] for fi in FIDS}
for line in open(YOLO):
    r = json.loads(line)
    fi = key2fi.get(r["stem"])
    if fi is None: continue
    x0, y0, x1, y1 = r["xyxy_original"]
    for dd in r["detections"]:
        if dd["score"] < 0.25: continue
        mk = rle_decode(dd["rle"]["counts"], dd["rle"]["size"])
        mk = np.asarray(Image.fromarray(mk * 255).resize((x1 - x0, y1 - y0), Image.NEAREST)) > 0
        det[fi].append((x0, y0, mk))
yh = np.zeros(len(TG)); yfi = 0
for fi in FIDS:
    f = films[fi]; Hd, Wd = f["H"], f["W"]; U = np.zeros((Hd, Wd), bool)
    for x0, y0, mk in det[fi]:
        U[y0:y0 + mk.shape[0], x0:x0 + mk.shape[1]] |= mk[:Hd - y0, :Wd - x0]
    for i, t in enumerate(TG):
        if t["film"] != fi: continue
        tm, tx, ty = sys._masks[targets.index(t)]
        yh[i] = float((U[ty:ty + tm.shape[0], tx:tx + tm.shape[1]] & tm).any())
    lab, n = ndimage.label(U[::2, ::2], structure=np.ones((3, 3)))
    if n:
        touched = set(np.unique(lab[sys._anyann[fi][:lab.shape[0], :lab.shape[1]] & (lab > 0)]).tolist())
        yfi += n - len(touched - {0})
FITS[("yolo11l_seg", "supervised", "det")] = dict(pod(yh), fi100=yfi / LEN100, fcr=None, film_det=float(np.mean([yh[film_of == r].max() for r in rad])))
print("YOLO a90", FITS[("yolo11l_seg", "supervised", "det")]["a90"], "fi100", yfi / LEN100, flush=True)


# ------------------------------------------------------------------ comparisons and output
def diff(a, b):
    x, y = FITS[a]["a90_boot"], FITS[b]["a90_boot"]; d = x - y; d = d[np.isfinite(d)]
    pt = (FITS[a]["a90"] - FITS[b]["a90"]) if (FITS[a]["a90"] is not None and FITS[b]["a90"] is not None) else None
    return dict(d=pt, lo=float(np.percentile(d, 2.5)) if len(d) else None, hi=float(np.percentile(d, 97.5)) if len(d) else None, n_finite=int(len(d)))


for h in ("H1", "H2"):
    for b in ("resnet18", "vgg11_bn"): OUT["cmp"][f"{h}|caa|prism-{b}"] = diff(("prismr+paug", "caa", h), (b, "caa", h))
OUT["cmp"]["commission|prism-yolo"] = diff(("prismr+paug", "caa", "commission"), ("yolo11l_seg", "supervised", "det"))
OUT["cmp"]["H2|prism-yolo"] = diff(("prismr+paug", "caa", "H2"), ("yolo11l_seg", "supervised", "det"))
for k, v in FITS.items():
    OUT["fits"]["|".join(k)] = {kk: vv for kk, vv in v.items() if kk != "a90_boot"}
OUT["operating_curve"] = OC
json.dump(OUT, open("r12/r12_summary.json", "w"), indent=1, default=lambda o: None if (isinstance(o, float) and not np.isfinite(o)) else (o.item() if hasattr(o, "item") else o))
json.dump([dict(film=t["film"], cls=t["cls"], d_px=t["d_px"]) for t in TG], open("r12/r12_targets.json", "w"))
for k, v in FITS.items():
    print("|".join(k), "POD", round(v["pod_all"] * 100, 1), "a90", None if v["a90"] is None else round(v["a90"], 2), "a90/95", None if v["a90_95"] is None else round(v["a90_95"], 2), "reach", round(v["share_reached"] * 100), "FI/100mm", round(v["fi100"], 2),
          "FCR", None if v.get("fcr") is None else round(v["fcr"] * 100, 1), "film", round(v["film_det"] * 100, 1))
print(OUT["cmp"])
