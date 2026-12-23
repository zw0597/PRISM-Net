"""R12 (reviewer_protocol.md): rebuild whole 8-bit SWRD test radiographs from the WeldSAGE native-resolution window export,
and rebuild the stored SWRD tiles of these films for gate G1.  Writes r12/films/<stem>.npz and r12/g1_tiles.npz."""
import json, os, re, sys, collections
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, os.environ.get("WINDOW_CODE", "code/weldsage"))
from window_targets import film_windows_deduplicated

WIN = os.environ.get("SWRD_WINDOWS", "data/swrd_windows896/")
ANN = os.environ.get("SWRD_ANN", "data/swrd_annotations/")
OUT = "r12/films/"; os.makedirs(OUT, exist_ok=True)
T, H = 227, 113

have = collections.defaultdict(dict)
for r in ("train", "val"):
    for f in os.listdir(WIN + r):
        m = re.match(r"\d+_(.+)__w(\d+)\.png", f); have[m.group(1)][int(m.group(2))] = (r, WIN + r + "/" + f)
man = json.load(open(ANN + "source_manifest.json"))
mem = {m.lower(): e["stem"] for e in man for m in e["members"]}; canon = {e["stem"].lower(): e["stem"] for e in man}
SP = json.load(open("swrd/swrd_split.json"))

films = []
for n in SP["test"]:
    st = canon.get(n.lower()) or mem.get(n.lower())
    if st is None: continue
    d = json.load(open(ANN + "labels/" + st + ".json"))
    W = film_windows_deduplicated(d["imageWidth"], d["imageHeight"])
    for key in (n.lower(), st.lower()):
        if key in have:
            h = have[key]
            if all(i in h for i in range(len(W))) and h[0][0] == "val":
                films.append(dict(name=n, stem=st, key=key, W=d["imageWidth"], H=d["imageHeight"]))
            break
print("films", len(films), flush=True)


def rebuild(f):
    d = json.load(open(ANN + "labels/" + f["stem"] + ".json"))
    acc = np.zeros((f["H"], f["W"]), np.float32); cnt = np.zeros_like(acc)
    for i, w in enumerate(film_windows_deduplicated(f["W"], f["H"])):
        im = Image.open(have[f["key"]][i][1]).convert("L").resize((w.right - w.left, w.bottom - w.top), Image.Resampling.LANCZOS)
        acc[w.top:w.bottom, w.left:w.right] += np.asarray(im, np.float32); cnt[w.top:w.bottom, w.left:w.right] += 1
    assert cnt.min() > 0, f["stem"]
    img = np.clip(np.round(acc / cnt), 0, 255).astype(np.uint8)
    weld = Image.new("L", (f["W"], f["H"]), 0); dr = ImageDraw.Draw(weld)
    for s in d["shapes"]:
        if s["label"] == "焊缝": dr.polygon([tuple(p) for p in s["points"]], fill=1)
    return img, np.asarray(weld, bool), d["shapes"]


S = np.load("swrd/swrd_tiles80.npz"); X8, Y, IMG, CEN = S["X"], S["y"], S["img"], S["cen"]
g1_idx, g1_X = [], []
for j, f in enumerate(films):
    img, weld, shapes = rebuild(f)
    np.savez_compressed(OUT + f["key"] + ".npz", img=img, weld=weld)
    if weld.sum() >= 1000:
        lo, hi = np.percentile(img[weld], [1, 99])
        a8 = np.clip((img.astype(np.float32) - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
        for i in np.where(IMG == f["name"])[0]:
            cx, cy = CEN[i]
            t = Image.fromarray(a8[cy - H:cy - H + T, cx - H:cx - H + T]).resize((80, 80), Image.BILINEAR)
            g1_idx.append(i); g1_X.append(np.asarray(t, np.uint8))
    if j % 20 == 0: print(j, f["key"], img.shape, flush=True)
json.dump(films, open("r12/films.json", "w"))
g1_idx = np.array(g1_idx); g1_X = np.array(g1_X)
mad = np.abs(g1_X.astype(np.float32) - X8[g1_idx].astype(np.float32)).mean((1, 2))
np.savez_compressed("r12/g1_tiles.npz", idx=g1_idx, X=g1_X, mad=mad)
print("G1 tiles", len(g1_idx), "median MAD", float(np.median(mad)), "p90", float(np.percentile(mad, 90)), flush=True)
