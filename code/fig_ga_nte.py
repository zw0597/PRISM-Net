"""Graphical abstract for Nondestructive Testing and Evaluation (T&F, width 525 px), drawn from the v7 design.\nv7 for NDT & E International (v6 enlarged text; v7 adds a readable footnote block under the three panels:
measurement-condition key with the frozen model 45.8%, UP bootstrap / GUM Suppl. 1 / ECE, and the wire-IQI pixel pitch rule)
v5 header:  (panel (c): label-free POD in mm plus few-label commissioning on whole radiographs)
v4 header follows: (Elsevier: >= 1328 x 531 px; here 2640 x 1180 px). Panel (c) shows probability of
detection on the new system in millimetres (R11) instead of accuracy; small notes enlarged for reading at journal size.
(a) leakage audit and accuracy under three measurement conditions, (b) one acquisition model used three ways
(PAug + orbit consistency, content-aware alignment on the classifier's own sound weld, uncertainty propagation) and the
evidential-conformal decision, (c) label-free transfer to a new X-ray system for all fifteen models.
All numbers and images come from the files behind the article's tables. Run from the work directory:
    FIG_OUT=<latex>/figs/ python fig_ga3.py"""
import json, os
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle, FancyBboxPatch

W = "./"; OUT = os.environ.get("FIG_OUT", "../latex/figs/")
from matplotlib import font_manager
for f in ("Arial.ttf", "Arial Bold.ttf", "Arial Italic.ttf", "Arial Bold Italic.ttf"):
    fp = "/System/Library/Fonts/Supplemental/" + f
    if os.path.exists(fp): font_manager.fontManager.addfont(fp)
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica"], "mathtext.fontset": "custom",
                     "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "axes.linewidth": 0.8})
BLUE, RED, TEAL, GREEN, GREY, INK, MUTE = "#1f5fa8", "#b22222", "#0b6e4f", "#1b7a3a", "#8c8c8c", "#1a1a1a", "#4d4d4d"

# ------------------------------------------------------------------ data
S = json.load(open(W + "summary.json")); CFG = json.load(open(W + "paper_cfg.json")); OM = CFG["official_models"]
acc_off = S["official"]["prismr+paug"]["acc"] * 100; acc_grp = S["agg"]["prismr+paug"]["acc"][0] * 100
drop = [S["official"][m]["acc"] * 100 - S["agg"][m]["acc"][0] * 100 for m in OM]
P = json.load(open(W + "results/swrd_pga.json"))["models"]; C9 = json.load(open(W + "r9_post.json"))
MODELS = CFG["main"] + CFG["paug_baselines"]
frozen = P["prismr+paug"]["frozen"]["acc"] * 100; caa = C9["prismr+paug"]["caa"]["acc"] * 100
slope = {m: (C9[m]["pgaR_bn"]["acc"] * 100, C9[m]["caa"]["acc"] * 100) for m in MODELS}
nup = sum(b > a for a, b in slope.values()); nsig = sum(C9[m]["caa-pgaR_bn"]["lo"] > 0 for m in MODELS)
ece_no = np.mean([C9[m]["caa_bn"]["ece"] for m in MODELS]) * 100; ece_up = np.mean([C9[m]["caa_bn_up"]["ece"] for m in MODELS]) * 100
# images: RIAWELC crack tile with two PAug draws; one SWRD test radiograph for content-aware alignment
R = np.load(W + "riawelc_80.npz"); I0 = R["X"][19819].astype(float) / 255
paug = [np.clip(c * I0 ** g, 0, 1) for c, g in ((0.70, 1.45), (1.10, 0.70))]
SW = np.load(W + "swrd/swrd_tiles80.npz"); X, IMG = SW["X"], SW["img"]
pr = np.load(W + "swrd/swrd_probs_pga.npz")["prismr+paug|R"][0]
RX, RY = R["X"][::3], R["y"][::3]; ndm, nds = RX[RY == 0].astype(float).mean() / 255, RX[RY == 0].astype(float).std() / 255
RAD = "DJ-RT-20221209-88"; k = np.where(IMG == RAD)[0]; ref = k[pr[k, 0] >= 0.9]; dfc = [i for i in k if i not in ref]
fs = X[ref].astype(float) / 255; tile_def = X[dfc[0]].astype(float) / 255
aligned = np.clip((tile_def - fs.mean()) / fs.std() * nds + ndm, 0, 1)
UPX = json.load(open(W + "ga_up_example.json"))
POD = json.load(open(W + "pod_summary.json")); PF = POD["fits"]; MM = 0.043; GR = np.array(POD["grid"]) * MM
SCAN = json.load(open(W + "r12/r12_summary.json"))
CM = json.load(open(W + "r13/r13_summary.json"))      # PRISM-Net fold 0 on the pore tile: 32 bootstrap corrections (UP)


def draw(scale, rich, fname):
    FOOT = 132; H = 295 + FOOT
    fig = plt.figure(figsize=(6.6, H / 100), dpi=100 * scale)
    bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, 660); bg.set_ylim(-FOOT, 295); bg.axis("off")
    pt = lambda px: px * 72 / 100

    def T(x, y, s, px=16, c=INK, w="normal", ha="center", va="center", **kw):
        bg.text(x, y, s, fontsize=pt(px), color=c, fontweight=w, ha=ha, va=va, zorder=6, **kw)

    def A(x, y, w, h):
        a = fig.add_axes([x / 660, (y + FOOT) / H, w / 660, h / H]); a.patch.set_alpha(0); return a

    def arrow(x0, y0, x1, y1, c=INK, lw=1.5):
        bg.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=10, color=c, lw=lw, shrinkA=0, shrinkB=0, zorder=5))

    def tile(x, y, s, im, ec="#444444", lw=1.0):
        a = A(x, y, s, s); a.imshow(im, cmap="gray", vmin=0, vmax=1, interpolation="bilinear"); a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values(): sp.set_color(ec); sp.set_linewidth(lw)
        return a

    for xv in (214, 452):
        bg.plot([xv, xv], [6, 287], color="#cfcfcf", lw=0.8)
    bg.plot([6, 654], [2, 2], color="#cfcfcf", lw=0.8)

    # ================================================= (a) audit and the three measurement conditions
    T(6, 280, "(a) Leakage audit", 16, w="bold", ha="left")
    T(6, 258, "2443/2443 test tiles", 16, RED, ha="left")
    T(6, 240, "copied in training", 16, MUTE, ha="left")
    ax = A(14, 50, 196, 150)
    vals = [acc_off, acc_grp, caa]; cols = [RED, BLUE, TEAL]
    bars = ax.bar([0, 1, 2], vals, width=0.62, color=["white", BLUE, TEAL], edgecolor=cols, linewidth=1.6, zorder=2)
    bars[0].set_hatch("////")
    ax.plot([1.78, 2.22], [frozen, frozen], color=INK, lw=1.2, ls=(0, (2, 1.5)), zorder=3)
    for x, v, c in zip([0, 1, 2], vals, cols):
        ax.text(x, v + 3, f"{v:.1f}", ha="center", va="bottom", fontsize=pt(16), color=c, fontweight="bold")
    ax.set_ylim(0, 118); ax.set_xlim(-0.5, 2.5); ax.set_yticks([])
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["same\nfilm", "new\nfilm", "new\nsystem"], fontsize=pt(16), linespacing=0.95)
    for s_ in ("top", "right", "left"): ax.spines[s_].set_visible(False)
    ax.tick_params(length=0, pad=2)
    if rich:
        T(6, 223, f"8 backbones lose {min(drop):.0f}–{max(drop):.0f} pts", 12, MUTE, ha="left")
        T(6, 208, "on unseen films", 12, MUTE, ha="left")

    # ================================================= (b) one acquisition model, three uses + decision layer
    T(220, 280, "(b) One acquisition model", 16, w="bold", ha="left")
    T(446, 254, r"$\tilde{I}=c\,I^{\,g}$", 17, ha="right")
    # row 1: training (PAug + orbit consistency)
    y1, s = 200, 38
    T(220, 254, "train", 16, MUTE, ha="left")
    tile(222, y1, s, I0); arrow(263, y1 + s / 2, 290, y1 + s / 2, BLUE)
    tile(294, y1, s, paug[0]); T(343, y1 + s / 2, "≈", 18, BLUE, w="bold"); tile(354, y1, s, paug[1])
    T(398, y1 + s / 2 + 8, "PAug", 16, BLUE, w="bold", ha="left"); T(398, y1 + s / 2 - 10, "+OC", 16, BLUE, ha="left")
    # row 2: new system, content-aware alignment on the classifier's own sound weld
    y2, s2 = 112, 30
    T(220, 180, "new system", 16, MUTE, ha="left")
    xs = 222
    tile(xs, y2 + 4, s2, X[dfc[0]] / 255, ec=RED, lw=1.8)
    bg.plot([xs + 3, xs + s2 - 3], [y2 + 7, y2 + s2 + 1], color=RED, lw=1.4, zorder=7)
    for j, i in enumerate(ref[:3]):
        tile(xs + (j + 1) * (s2 + 4), y2 + 4, s2, X[i] / 255, ec=GREEN, lw=1.8)
    arrow(xs + 4 * (s2 + 4) + 2, y2 + 4 + s2 / 2, xs + 4 * (s2 + 4) + 28, y2 + 4 + s2 / 2, TEAL)
    tile(xs + 4 * (s2 + 4) + 32, y2, 38, aligned, ec=TEAL, lw=2.0)
    T(400, y2 + 52, "CAA", 16, TEAL, w="bold", ha="left")
    T(222, y2 - 14, "sound weld = reference", 16, GREEN, ha="left")
    # row 3: uncertainty propagation and decision
    y3 = 22
    ah = A(224, y3 + 2, 58, 44); pm = np.array(UPX["p_mean"]); lo = np.array(UPX["p_lo"]); hi = np.array(UPX["p_hi"])
    ah.bar(range(4), pm, width=0.7, color=[GREY, TEAL, GREY, GREY], zorder=2)
    ah.errorbar(range(4), pm, yerr=[pm - lo, hi - pm], fmt="none", ecolor=INK, elinewidth=0.9, capsize=1.5 * scale, zorder=3)
    ah.set_ylim(0, 1.02); ah.set_xlim(-0.6, 3.6); ah.set_xticks([]); ah.set_yticks([])
    for s_ in ("top", "right", "left"): ah.spines[s_].set_visible(False)
    if rich:
        ah.scatter(range(4), UPX["p_single"], marker="_", s=30, color=RED, zorder=4)
    T(286, y3 + 24, "UP", 16, TEAL, w="bold", ha="left")
    tri = Polygon([[322, y3 + 6], [356, y3 + 6], [339, y3 + 40]], closed=True, fc="#eef3fa", ec=BLUE, lw=1.2, zorder=4); bg.add_patch(tri)
    bg.scatter([341], [y3 + 16], s=8 * scale ** 2, color=BLUE, zorder=5)
    T(364, y3 + 32, "accept", 16, BLUE, ha="left"); T(364, y3 + 12, "or refer", 16, MUTE, ha="left")
    if rich:
        T(222, 155, "defect", 12, RED, ha="left")
        T(258, 155, "called sound (p ≥ 0.9)", 12, GREEN, ha="left")
        T(222, 84, "no labels, no target pool", 12, TEAL, ha="left")

    # ================================================= (c) new X-ray system: whole radiographs, operating curves
    T(458, 280, "(c) New X-ray system", 16, w="bold", ha="left")
    T(458, 258, "whole radiographs, 143 films", 14, MUTE, ha="left")
    ax = A(492, 62, 150, 150)
    cs = [r for r in CM["curves"]["prismr+paug|b5|S|cons"] if r["fcr"] < 0.5]
    ax.plot([r["fi100"] for r in cs], [r["pod"] * 100 for r in cs], color=TEAL, lw=2.6, zorder=3)
    v = CM["fits"]["prismr+paug|b5|S|cons"]; ax.scatter([v["fi100"]], [v["pod_all"] * 100], s=46, color=TEAL, edgecolors=INK, linewidths=0.8, zorder=5)
    Y = CM["yolo"]; ax.scatter([Y["fi100"]], [Y["pod_all"] * 100], s=90, marker="*", color=RED, zorder=5)
    ax.set_xlim(0, 3.2); ax.set_ylim(40, 101)
    ax.set_xticks([0, 1, 2, 3]); ax.set_xticklabels(["0", "1", "2", "3"], fontsize=pt(12))
    ax.set_yticks([50, 75, 100]); ax.set_yticklabels(["50", "75", "100"], fontsize=pt(12))
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(length=3, pad=2)
    T(492, 222, "POD (%)", 13, ha="left")
    T(567, 34, "false indications / 100 mm", 12)
    # key, written in the empty lower-right part of the axes
    kx = 532
    bg.plot([kx, kx + 14], [126, 126], color=TEAL, lw=2.6, zorder=6); bg.scatter([kx + 7], [126], s=34, color=TEAL, edgecolors=INK, linewidths=0.8, zorder=7)
    T(kx + 18, 127, "79 labeled films", 12, TEAL, w="bold", ha="left")
    T(kx + 18, 112, f"POD {v['pod_all']*100:.0f}% at {v['fi100']:.2f}", 12, TEAL, ha="left")
    bg.scatter([kx + 7], [92], s=70, marker="*", color=RED, zorder=7)
    T(kx + 18, 93, "supervised,", 12, RED, ha="left")
    T(kx + 18, 78, f"1522 films: {Y['pod_all']*100:.0f}%", 12, RED, ha="left")
    # ================================================= footnotes (12 px = 8.6 pt at 13 cm width)
    FT = {"a": [(6, ["bars: accuracy of PRISM-Net (%)", "same film: repeatability;", "new film: intermediate precision;", "new system: reproducibility;", "dashed: frozen model, 45.8%"], 204)],
          "b": [(220, ["Beer–Lambert model; PAug samples (c, g);", "OC: same evidence for two draws.", "content-aware alignment: any classifier;", "UP: bootstrap of the correction;", "(GUM Suppl. 1); mean ECE 38.2 → 31.7%;", "bars: pore tile; mean and 5–95% range", "over 32 corrections; red: single correction;", "evidential head + conformal sets;", "classes ND, PO, LP, CR."], 228)],
          "c": [(458, ["no labels: 15/15 models improve;", "a90 = 5.0 mm at 0.043 mm/px;", "0.043 mm/px from the wire IQI;", "2.8 false indications per 100 mm.", "threshold: 124 other labeled films,", "≤ 1 false indication per 100 mm."], 200)]}
    for key, blocks in FT.items():
        for x0, lines, wmax in blocks:
            for i, ln in enumerate(lines):
                if rich:
                    T(x0, -12 - i * 14, ln, 12, MUTE, ha="left")
    fig.savefig(fname, dpi=100 * scale)
    plt.close(fig)


os.makedirs(OUT, exist_ok=True)
# Taylor & Francis: graphical abstract at most 525 px wide, separate file named GraphicalAbstract1 (.png/.jpg/.tiff)
SC = 525 / 660
draw(SC, True, OUT + "GraphicalAbstract1.png")
from PIL import Image
im = Image.open(OUT + "GraphicalAbstract1.png").convert("RGB"); print(im.size)
im.save(OUT + "GraphicalAbstract1.png", dpi=(300, 300))
im.save(OUT + "GraphicalAbstract1.tiff", compression="tiff_lzw", dpi=(300, 300))
