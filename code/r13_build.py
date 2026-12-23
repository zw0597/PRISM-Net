"""R13 (reviewer_protocol.md): labelled scan windows of the L20 radiographs (training) and scan windows of the V radiographs
(threshold calibration), cut from the native-resolution window export wherever a whole 227-px window is covered.
Writes r13/train_windows.npz (X, y, film) and r13/cal_windows.npz (X, geo, annfree, film, weld_cols)."""
import json, os, re, sys, collections
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, os.environ.get("WINDOW_CODE", "code/weldsage"))
from window_targets import film_windows_deduplicated

WIN = os.environ.get("SWRD_WINDOWS", "data/swrd_windows896/")
ANN = os.environ.get("SWRD_ANN", "data/swrd_annotations/")
T, H, STEP = 227, 113, 113
TGT = {"气孔": 1, "未焊透": 2, "裂纹": 3}
os.makedirs("r13", exist_ok=True)
have = collections.defaultdict(dict)
for r in ("train", "val"):
    for f in os.listdir(WIN + r):
        m = re.match(r"\d+_(.+)__w(\d+)\.png", f); have[m.group(1)][int(m.group(2))] = WIN + r + "/" + f
man = json.load(open(ANN + "source_manifest.json"))
mem = {m.lower(): e["stem"] for e in man for m in e["members"]}; canon = {e["stem"].lower(): e["stem"] for e in man}
SP = json.load(open("swrd/swrd_split.json"))


def film(n):
    st = canon.get(n.lower()) or mem.get(n.lower())
    if st is None: return None
    d = json.load(open(ANN + "labels/" + st + ".json")); Wd, Hd = d["imageWidth"], d["imageHeight"]
    h = have.get(n.lower()) or have.get(st.lower())
    if not h: return None
    acc = np.zeros((Hd, Wd), np.float32); cnt = np.zeros_like(acc)
    for i, w in enumerate(film_windows_deduplicated(Wd, Hd)):
        if i not in h: continue
        im = Image.open(h[i]).convert("L").resize((w.right - w.left, w.bottom - w.top), Image.Resampling.LANCZOS)
        acc[w.top:w.bottom, w.left:w.right] += np.asarray(im, np.float32); cnt[w.top:w.bottom, w.left:w.right] += 1
    cov = cnt > 0
    img = np.where(cov, np.clip(np.round(acc / np.maximum(cnt, 1)), 0, 255), 0).astype(np.uint8)
    weld = Image.new("L", (Wd, Hd), 0)
    dr = ImageDraw.Draw(weld)
    for s in d["shapes"]:
        if s["label"] == "焊缝": dr.polygon([tuple(p) for p in s["points"]], fill=1)
    weld = np.asarray(weld, bool)
    anyann = np.zeros((Hd, Wd), bool); tmask = []
    for s in d["shapes"]:
        if s["label"] == "焊缝" or s.get("shape_type", "polygon") != "polygon" or len(s["points"]) < 3: continue
        m = Image.new("L", (Wd, Hd), 0); ImageDraw.Draw(m).polygon([tuple(p) for p in s["points"]], fill=1); m = np.asarray(m, bool)
        anyann |= m
        if s["label"] in TGT and m.any(): tmask.append((TGT[s["label"]], m))
    return img, cov, weld, anyann, tmask


def windows(n):
    r = film(n)
    if r is None: return None
    img, cov, weld, anyann, tmask = r
    if (weld & cov).sum() < 1000: return None
    lo, hi = np.percentile(img[weld & cov], [1, 99])
    a8 = np.clip((img.astype(np.float32) - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    X, Y, G, F = [], [], [], []
    for cy in range(H, img.shape[0] - H, STEP):
        for cx in range(H, img.shape[1] - H, STEP):
            if not weld[cy, cx] or not cov[cy - H:cy - H + T, cx - H:cx - H + T].all(): continue
            sl = (slice(cy - H, cy - H + T), slice(cx - H, cx - H + T))
            best, lab = 0, None
            for c, m in tmask:
                ov = int(m[sl].sum()); A = int(m.sum())
                if (ov >= 0.5 * A or ov >= 0.25 * T * T) and ov > best: best, lab = ov, c
            free = not anyann[sl].any()
            y = 0 if free else (lab if lab is not None else -1)
            t = Image.fromarray(a8[sl]).resize((80, 80), Image.BILINEAR)
            X.append(np.asarray(t, np.uint8)); Y.append(y); G.append((cx, cy)); F.append(free)
    return np.array(X), np.array(Y), np.array(G), np.array(F)


out = {"train": [], "cal": []}
for role, names in (("train", SP["adapt_20"]), ("cal", SP["V"])):
    Xs, Ys, Gs, Fs, Ns, cols = [], [], [], [], [], {}
    for j, n in enumerate(names):
        w = windows(n)
        if w is None or not len(w[0]): continue
        X, Y, G, Fr = w; Xs.append(X); Ys.append(Y); Gs.append(G); Fs.append(Fr); Ns += [n] * len(X); cols[n] = int(len(set(G[:, 0].tolist())))
        if j % 50 == 0: print(role, j, n, len(X), flush=True)
    X = np.concatenate(Xs); Y = np.concatenate(Ys); G = np.concatenate(Gs); Fr = np.concatenate(Fs); N = np.array(Ns)
    if role == "train":
        k = Y >= 0
        np.savez_compressed("r13/train_windows.npz", X=X[k], y=Y[k], film=N[k])
        print("train windows", int(k.sum()), "films", len(set(N.tolist())), "by class", np.bincount(Y[k], minlength=4).tolist(),
              "L5 films", len(set(N.tolist()) & set(SP["adapt_5"])), flush=True)
    else:
        np.savez_compressed("r13/cal_windows.npz", X=X, geo=G, annfree=Fr, film=N, y=Y)
        json.dump(cols, open("r13/cal_weld_cols.json", "w"))
        print("cal windows", len(X), "films", len(cols), "annfree", int(Fr.sum()), "weld m", round(sum(cols.values()) * STEP * 0.043 / 1000, 1), flush=True)
