"""R13 (reviewer_protocol.md): fine-tune one fold model with the article's round-2 recipe on the labelled L tiles (arm T) or on the
L tiles plus the labelled scan windows of L (arm S), then score the scanned test windows (R12) and the calibration windows.
Usage: python r13_ft.py --model prismr+paug --fold 0 --budget 5 --arm S     -> r13/ft/<model>_f<fold>_b<budget>_<arm>.npz"""
import argparse, json, math, os, sys
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "."); from models import build
p = argparse.ArgumentParser(); p.add_argument("--model"); p.add_argument("--fold", type=int); p.add_argument("--budget", type=int)
p.add_argument("--arm"); p.add_argument("--device", default="cpu")
a = p.parse_args(); torch.set_num_threads(2); torch.manual_seed(0); np.random.seed(0)
DEV = torch.device("mps" if a.device == "mps" and torch.backends.mps.is_available() else "cpu")
K = 4
RECIPE = json.load(open("swrd/round2_selection.json"))[f"{a.model}|{a.budget}"]
S = np.load("swrd/swrd_tiles80.npz"); SP = json.load(open("swrd/swrd_split.json"))
LIMG = set(SP["adapt_5" if a.budget == 5 else "adapt_20"])
tr = np.where(np.isin(S["img"], list(LIMG)))[0]; U = np.where(np.isin(S["img"], SP["U"]))[0]
Xt = S["X"][tr]; Yt = S["y"][tr]
if a.arm == "S":
    Wn = np.load("r13/train_windows.npz"); k = np.isin(Wn["film"], list(LIMG))
    Xt = np.concatenate([Xt, Wn["X"][k]]); Yt = np.concatenate([Yt, Wn["y"][k]])
XT = torch.from_numpy(Xt).unsqueeze(1); YT = Yt.astype(np.int64)
XU = torch.from_numpy(S["X"][U]).unsqueeze(1)
base = a.model.split("+")[0]; use_paug = "+paug" in a.model; edl = base.startswith("prism") and "_ce" not in base
wp = f"results/{a.model}_group_f{a.fold}_s0.pt"; wp = wp if os.path.exists(wp) else f"rerun/{a.model}_group_f{a.fold}_s0.pt"
net = build(base, 80); net.load_state_dict(torch.load(wp, map_location="cpu")); net = net.to(DEV)


def augment(xb):                                   # as swrd_finetune2.py
    B, _, Hh, Ww = xb.shape; pad = 8
    xp = F.pad(xb, (pad, pad, pad, pad), mode="reflect")
    i = torch.randint(0, 2 * pad + 1, (B,)); j = torch.randint(0, 2 * pad + 1, (B,))
    out = torch.stack([xp[b, :, i[b]:i[b] + Hh, j[b]:j[b] + Ww] for b in range(B)])
    fh = torch.rand(B) < 0.5; fv = torch.rand(B) < 0.5
    out[fh] = out[fh].flip(-1); out[fv] = out[fv].flip(-2)
    return out


def paug(xb, pr=0.8):                              # as swrd_finetune2.py
    B = xb.shape[0]; on = (torch.rand(B, 1, 1, 1) < pr).float()
    c = torch.empty(B, 1, 1, 1).uniform_(0.6, 1.15); g = torch.exp(torch.empty(B, 1, 1, 1).uniform_(math.log(0.67), math.log(1.5)))
    x = (c * xb.clamp_min(1e-4) ** g).clamp(0, 1)
    ka = torch.empty(B, 1, 1, 1).uniform_(0.0, 4e-3); kb = torch.empty(B, 1, 1, 1).uniform_(0.0, 1e-3)
    x = (x + torch.sqrt(ka * x + kb) * torch.randn_like(x)).clamp(0, 1)
    return on * x + (1 - on) * xb


def edl_loss(z, t, lam):
    alpha = F.softplus(z) + 1.0; Ssum = alpha.sum(1, keepdim=True); yoh = F.one_hot(t, K).float()
    risk = (yoh * (torch.digamma(Ssum) - torch.digamma(alpha))).sum(1)
    at = yoh + (1 - yoh) * alpha; St = at.sum(1)
    kl = (torch.lgamma(St) - math.lgamma(K) - torch.lgamma(at).sum(1) + ((at - 1) * (torch.digamma(at) - torch.digamma(St)[:, None])).sum(1))
    return (risk + lam * kl).mean()


@torch.no_grad()
def adabn(model):
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm): m.reset_running_stats(); m.momentum = None
    model.train()
    for k in range(0, len(XU), 256): model(XU[k:k + 256].float().to(DEV) / 255.0)
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm): m.momentum = 0.1


def train(model, X, Y, steps, lr):
    warm = max(1, steps // 10)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    model.train(); rng = np.random.default_rng(0)
    for _ in range(steps):
        j = rng.choice(len(X), 64, replace=len(X) < 64)
        xb = augment(X[torch.from_numpy(j)].float() / 255.0)
        if use_paug: xb = paug(xb)
        z = model(xb.to(DEV)); yb = torch.from_numpy(Y[j]).to(DEV)
        loss = edl_loss(z, yb, 0.2) if edl else F.cross_entropy(z, yb)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
    model.eval()


@torch.no_grad()
def predict(model, X8):
    X = torch.from_numpy(X8).unsqueeze(1)
    Z = torch.cat([model(X[k:k + 1024].float().to(DEV) / 255.0).cpu() for k in range(0, len(X), 1024)]).double()
    return ((F.softplus(Z) + 1) / (F.softplus(Z) + 1).sum(1, keepdim=True) if edl else F.softmax(Z, 1)).numpy().astype(np.float32)


if RECIPE != "C0": adabn(net)
if RECIPE == "C2": use_paug = False
if RECIPE == "C0": train(net, XT, YT, 200, 5e-4)
else: train(net, XT, YT, 400, 1e-3)
if RECIPE == "C3":
    P1 = predict(net, S["X"][U]); keep = P1.max(1) >= 0.9
    X2 = torch.cat([XT, XU[torch.from_numpy(np.where(keep)[0])]]); Y2 = np.concatenate([YT, P1[keep].argmax(1)])
    train(net, X2, Y2, 200, 5e-4)
os.makedirs("r13/ft", exist_ok=True)
test = predict(net, np.load("r12/scan_tiles.npz")["X"]); cal = predict(net, np.load("r13/cal_windows.npz")["X"])
stored = predict(net, S["X"])
TE = np.isin(S["img"], SP["test"])
np.savez_compressed(f"r13/ft/{a.model}_f{a.fold}_b{a.budget}_{a.arm}.npz", test=test.astype(np.float16), cal=cal.astype(np.float16), stored=stored.astype(np.float16))
print(a.model, a.fold, a.budget, a.arm, RECIPE, "n_train", len(XT), "stored test acc", round(float((stored[TE].argmax(1) == S["y"][TE]).mean()), 4), flush=True)
