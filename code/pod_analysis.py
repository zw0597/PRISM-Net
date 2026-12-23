"""R11 (reviewer_protocol.md): hit/miss probability of detection (MIL-HDBK-1823A) on the SWRD test half.
Usage: python pod_analysis.py <annotation_dir>
<annotation_dir> holds the SWRD polygon files (labels/*.json, source_manifest.json); writes pod_sizes.json and pod_summary.json."""
import sys, os, json, math
import numpy as np
from PIL import Image, ImageDraw

ANN = sys.argv[1]
S = np.load("swrd/swrd_tiles80.npz"); Y, IMG, CEN = S["y"], S["img"], S["cen"]
SP = json.load(open("swrd/swrd_split.json")); TE = np.isin(IMG, SP["test"]); POOL = np.array(SP["pool"])
CFG = json.load(open("paper_cfg.json")); MODELS = CFG["main"] + CFG["paug_baselines"]
P0 = np.load("swrd/swrd_probs.npz"); P9 = np.load("swrd/swrd_probs_r9.npz")
ND, T, H = 0, 227, 113
CLS = {1: "气孔", 2: "未焊透", 3: "裂纹"}

# ------------------------------------------------------------------ defect sizes (equivalent diameter inside the tile window)
man = json.load(open(os.path.join(ANN, "source_manifest.json"))); mem = {m: e["stem"] for e in man for m in e["members"]}
have = set(f[:-5] for f in os.listdir(os.path.join(ANN, "labels")))
stem = lambda n: n if n in have else mem.get(n)
size = np.full(len(Y), np.nan); cache = {}
for i in np.where(TE & (Y > 0))[0]:
    st = stem(IMG[i])
    if st is None: continue
    if st not in cache: cache[st] = json.load(open(os.path.join(ANN, "labels", st + ".json")))["shapes"]
    cx, cy = CEN[i]; x0, y0 = cx - H, cy - H
    m = Image.new("L", (T, T), 0); dr = ImageDraw.Draw(m)
    for s in cache[st]:
        if s["label"] == CLS[int(Y[i])]:
            dr.polygon([(p[0] - x0, p[1] - y0) for p in s["points"]], fill=1)
    A = float(np.asarray(m, bool).sum())
    size[i] = 2 * math.sqrt(A / math.pi) if A > 0 else np.nan
annot = np.array([stem(n) is not None for n in IMG])
DEF = TE & (Y > 0) & np.isfinite(size)          # defect tiles used for POD
SND = TE & (Y == 0) & annot                      # sound tiles used for the false-call rate
json.dump({"n_test_radiographs": int(len(set(IMG[TE]))), "n_annotated_test_radiographs": int(len(set(IMG[TE & annot]))),
           "n_defect_tiles": int(DEF.sum()), "n_sound_tiles": int(SND.sum()),
           "size_px": {str(i): float(size[i]) for i in np.where(DEF)[0]}}, open("pod_sizes.json", "w"))

# ------------------------------------------------------------------ hits
rng = np.random.default_rng(0); NC = [25, 50, 100, 200]; REP = 200
DRAWS = {n: [rng.choice(POOL, n, replace=False) for _ in range(REP)] for n in NC}     # identical to swrd_chain.py / r9_chain.py
EPS = 0.10


def qhat(p, y):
    n = len(y); s = 1 - p[np.arange(n), y]
    return np.quantile(s, min(1.0, math.ceil((n + 1) * (1 - EPS)) / n), method="higher")


def h1(P):                       # fractional detection over fold models
    return np.mean([(Pf.argmax(1) != ND) for Pf in P], 0)


def h2(P):                       # fractional "not accepted as sound" over fold models x recalibration draws
    acc = np.zeros(len(Y))
    for d in DRAWS[25]:
        c = np.isin(IMG, d)
        for Pf in P:
            q = qhat(Pf[c], Y[c]); sets = Pf >= 1 - q
            acc += sets[:, ND] & (sets.sum(1) == 1)
    return 1 - acc / (len(DRAWS[25]) * len(P))


# ------------------------------------------------------------------ POD fit
def fit(x, y, w=None, it=50):
    """logistic regression of fractional y on x (= ln a); returns (b0, b1) or None."""
    X = np.c_[np.ones_like(x), x]; b = np.zeros(2); w = np.ones_like(y) if w is None else w
    for _ in range(it):
        eta = X @ b; p = 1 / (1 + np.exp(-eta)); W = w * p * (1 - p) + 1e-12
        g = X.T @ (w * (y - p)); Hm = X.T @ (X * W[:, None])
        try: step = np.linalg.solve(Hm, g)
        except np.linalg.LinAlgError: return None
        b = b + step
        if np.abs(step).max() < 1e-9: break
    return b


def a90(b, amax):
    if b is None or b[1] <= 0: return np.inf
    la = (math.log(9) - b[0]) / b[1]; return math.exp(la) if la <= math.log(amax) else np.inf


lnA = np.log(size); AMAX = float(np.nanmax(size[DEF])); AMIN = float(np.nanmin(size[DEF]))
GRID = np.exp(np.linspace(math.log(AMIN), math.log(AMAX), 60))
rad_def = np.unique(IMG[DEF]); idx_def = {r: np.where(DEF & (IMG == r))[0] for r in rad_def}
rad_snd = np.unique(IMG[SND]); idx_snd = {r: np.where(SND & (IMG == r))[0] for r in rad_snd}
B = 2000; br = np.random.default_rng(0)
BOOT_D = [np.concatenate([idx_def[r] for r in br.choice(rad_def, len(rad_def))]) for _ in range(B)]
BOOT_S = [np.concatenate([idx_snd[r] for r in br.choice(rad_snd, len(rad_snd))]) for _ in range(B)]
D0 = np.where(DEF)[0]; S0 = np.where(SND)[0]


def pod_stats(hit):
    b = fit(lnA[D0], hit[D0]); a = a90(b, AMAX)
    bb = [fit(lnA[i], hit[i]) for i in BOOT_D]; ab = np.array([a90(x, AMAX) for x in bb])
    curves = np.array([1 / (1 + np.exp(-(x[0] + x[1] * np.log(GRID)))) for x in bb if x is not None])
    fcr = float(hit[S0].mean()); fb = np.array([hit[i].mean() for i in BOOT_S])
    return dict(b=None if b is None else b.tolist(), a90=a, a90_95=float(np.percentile(ab, 95)), a90_boot=ab,
                curve=(1 / (1 + np.exp(-(b[0] + b[1] * np.log(GRID))))).tolist() if b is not None else None,
                lo=np.percentile(curves, 2.5, 0).tolist(), hi=np.percentile(curves, 97.5, 0).tolist(),
                pod_all=float(hit[D0].mean()), pod_cls={c: float(hit[D0][Y[D0] == c].mean()) for c in (1, 2, 3)},
                fcr=fcr, fcr_lo=float(np.percentile(fb, 2.5)), fcr_hi=float(np.percentile(fb, 97.5)), fcr_boot=fb)


OUT = {"grid": GRID.tolist(), "a_min": AMIN, "a_max": AMAX, "n_defect": int(DEF.sum()), "n_sound": int(SND.sum()),
       "n_rad_def": int(len(rad_def)), "size_quartiles": np.percentile(size[DEF], [25, 50, 75]).tolist(), "fits": {}, "cmp": {}}
HITS = {}
for m in MODELS:
    for cond, P in (("frozen", P0[m]), ("caa", P9[f"{m}|caa"])):
        HITS[(m, cond, "H1")] = h1(P)
        if m in ("prismr+paug", "resnet18", "vgg11_bn"):
            HITS[(m, cond, "H2")] = h2(P)
ST = {k: pod_stats(v) for k, v in HITS.items()}
for k, v in ST.items():
    OUT["fits"]["|".join(k)] = {kk: vv for kk, vv in v.items() if kk not in ("a90_boot", "fcr_boot")}


def diff(a, b, key):
    x = ST[a][key + "_boot"] if key != "a90" else ST[a]["a90_boot"]; y = ST[b][key + "_boot"] if key != "a90" else ST[b]["a90_boot"]
    d = x - y; d = d[np.isfinite(d)]
    pt = (ST[a][key] - ST[b][key]) if np.isfinite(ST[a][key] - ST[b][key]) else float("nan")
    return dict(d=pt, lo=float(np.percentile(d, 2.5)) if len(d) else None, hi=float(np.percentile(d, 97.5)) if len(d) else None, n_finite=int(len(d)))


for h in ("H1", "H2"):
    for cond in ("frozen", "caa"):
        for b in ("resnet18", "vgg11_bn"):
            OUT["cmp"][f"{h}|{cond}|prism-{b}|a90"] = diff(("prismr+paug", cond, h), (b, cond, h), "a90")
            OUT["cmp"][f"{h}|{cond}|prism-{b}|fcr"] = diff(("prismr+paug", cond, h), (b, cond, h), "fcr")
    for m in ("prismr+paug", "resnet18", "vgg11_bn"):
        OUT["cmp"][f"{h}|{m}|caa-frozen|a90"] = diff((m, "caa", h), (m, "frozen", h), "a90")
json.dump(OUT, open("pod_summary.json", "w"), indent=1, default=lambda o: None if (isinstance(o, float) and not np.isfinite(o)) else o)
print("defect tiles", OUT["n_defect"], "radiographs", OUT["n_rad_def"], "sound tiles", OUT["n_sound"], "size range", round(AMIN, 1), round(AMAX, 1), "quartiles", np.round(OUT["size_quartiles"], 1))
for k in sorted(ST, key=lambda k: (k[2], k[1], k[0])):
    v = ST[k]; print(f"{k[2]} {k[1]:6s} {k[0]:24s} POD {v['pod_all']*100:5.1f} a90 {v['a90']:8.1f} a90/95 {v['a90_95']:8.1f} FCR {v['fcr']*100:5.1f} b1 {v['b'][1] if v['b'] else None}")
for k, v in OUT["cmp"].items(): print(k, v)
