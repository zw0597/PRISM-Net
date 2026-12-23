"""R12 (reviewer_protocol.md): gate G1 (prediction agreement on rebuilt stored tiles) and whole-radiograph scanning of the films in
r12/films.json with all fifteen models, frozen and with content-aware alignment (r9_chain.py stage "caa").
Writes r12/g1.json, r12/scan_tiles.npz (tile geometry) and r12/scan_probs.npz (model|cond -> (5, N, 4) float16)."""
import json, os, sys
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
sys.path.insert(0, "."); from models import build
torch.set_num_threads(4)
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
CFG = json.load(open("paper_cfg.json")); MODELS = CFG["main"] + CFG["paug_baselines"]
EDL = lambda m: m.split("+")[0].startswith("prism") and "_ce" not in m.split("+")[0]
RW = np.load("riawelc_80.npz"); YR = RW["y"]
ND_MEAN = float(RW["X"][::3][YR[::3] == 0].astype(np.float32).mean() / 255); ND_STD = float(RW["X"][::3][YR[::3] == 0].astype(np.float32).std() / 255)
la = np.log(np.maximum(RW["X"][::3].astype(np.float32), 1.0) / 255.0); MS = float(np.median(la)); SS = float(1.4826 * np.median(np.abs(la - MS)))
T, H, STEP = 227, 113, 113


def pga_r(x8):                                   # swrd_pga.py align() with the film's own statistics
    a = np.log(np.maximum(x8.astype(np.float32), 1.0) / 255.0); mt = np.median(a); st = 1.4826 * np.median(np.abs(a - mt))
    g = SS / max(st, 1e-3); lc = MS - g * mt
    return np.clip(np.exp(lc + g * a), 0, 1).astype(np.float32)


def to_p(Z, edl):
    Z = Z.double()
    if edl:
        a = F.softplus(Z) + 1; return (a / a.sum(1, keepdim=True)).numpy()
    return F.softmax(Z, 1).numpy()


@torch.no_grad()
def predict(net, X, bs=1024):
    X = torch.from_numpy(X).unsqueeze(1)
    return torch.cat([net(X[k:k + bs].to(DEV)).cpu() for k in range(0, len(X), bs)])


def load(m, f):
    p = f"results/{m}_group_f{f}_s0.pt"; p = p if os.path.exists(p) else f"rerun/{m}_group_f{f}_s0.pt"
    net = build(m.split("+")[0], 80); net.load_state_dict(torch.load(p, map_location="cpu")); return net.to(DEV).eval()


def run(net, edl, X8, groups):
    """frozen and CAA probabilities for uint8 tiles X8 grouped by film (dict film -> indices)."""
    FF = X8.astype(np.float32) / 255.0
    XR = np.empty_like(FF)
    for k in groups.values(): XR[k] = pga_r(X8[k])
    p0 = to_p(predict(net, FF), edl); pR = to_p(predict(net, XR), edl)
    XC = np.empty_like(FF)
    for k in groups.values():
        s = k[pR[k, 0] >= 0.9] if (pR[k, 0] >= 0.9).sum() >= 3 else k
        mu, sd = FF[s].mean(), FF[s].std()
        XC[k] = np.clip((FF[k] - mu) / max(sd, 1e-3) * ND_STD + ND_MEAN, 0, 1)
    return p0, to_p(predict(net, XC), edl)


films = json.load(open("r12/films.json"))
# ------------------------------------------------------------------ gate G1: prediction agreement on rebuilt stored tiles
S = np.load("swrd/swrd_tiles80.npz"); X8s, IMG = S["X"], S["img"]
G = np.load("r12/g1_tiles.npz"); gi, gX = G["idx"], G["X"]
grp = {}
for j, i in enumerate(gi): grp.setdefault(IMG[i], []).append(j)
grp = {k: np.array(v) for k, v in grp.items()}
agree, agree_s = [], []
P9 = np.load("swrd/swrd_probs_r9.npz")["prismr+paug|caa"]
for f in range(5):
    net = load("prismr+paug", f)
    _, pc_orig = run(net, True, X8s[gi], grp); _, pc_reb = run(net, True, gX, grp)
    agree.append((pc_orig.argmax(1) == pc_reb.argmax(1)).mean()); agree_s.append((pc_orig.argmax(1) == P9[f][gi].argmax(1)).mean())
g1 = dict(n_tiles=int(len(gi)), median_mad=float(np.median(G["mad"])), agreement=float(np.mean(agree)),
          agreement_per_fold=[float(a) for a in agree], sanity_stored_vs_r9=float(np.mean(agree_s)))
g1["pass"] = bool(g1["median_mad"] <= 4 and g1["agreement"] >= 0.90)
json.dump(g1, open("r12/g1.json", "w"), indent=1); print("G1", g1, flush=True)
if not g1["pass"]: sys.exit("gate G1 failed: stop")

# ------------------------------------------------------------------ scanning
tiles, geo = [], []
for fi, f in enumerate(films):
    z = np.load(f"r12/films/{f['key']}.npz"); img, weld = z["img"], z["weld"]
    if weld.sum() < 1000: continue
    lo, hi = np.percentile(img[weld], [1, 99])
    a8 = np.clip((img.astype(np.float32) - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    for cy in range(H, img.shape[0] - H, STEP):
        for cx in range(H, img.shape[1] - H, STEP):
            if not weld[cy, cx]: continue
            t = Image.fromarray(a8[cy - H:cy - H + T, cx - H:cx - H + T]).resize((80, 80), Image.BILINEAR)
            tiles.append(np.asarray(t, np.uint8)); geo.append((fi, cx, cy))
X = np.array(tiles); geo = np.array(geo)
np.savez_compressed("r12/scan_tiles.npz", geo=geo, X=X)
groups = {fi: np.where(geo[:, 0] == fi)[0] for fi in np.unique(geo[:, 0])}
print("scan tiles", len(X), "films", len(groups), flush=True)
out = {}
for m in MODELS:
    r0, rc = [], []
    for f in range(5):
        p0, pc = run(load(m, f), EDL(m), X, groups); r0.append(p0.astype(np.float16)); rc.append(pc.astype(np.float16))
    out[f"{m}|frozen"] = np.stack(r0); out[f"{m}|caa"] = np.stack(rc); print(m, flush=True)
np.savez_compressed("r12/scan_probs.npz", **out)
print("done", flush=True)
