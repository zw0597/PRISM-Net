"""Figure, table and macros for R12 (whole-radiograph scanning, POD in mm, operating curve, supervised reference).
Run from the work directory:  FIG_OUT=<latex>/figs/ TEX_OUT=<latex>/ python make_scan_figs.py"""
import json, os, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG = os.environ.get("FIG_OUT", "../latex/figs/"); TEX = os.environ.get("TEX_OUT", "../latex/")
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 8.5, "axes.linewidth": 0.6,
                     "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.4,
                     "mathtext.fontset": "dejavuserif", "axes.spines.top": False, "axes.spines.right": False})
BLUE, DARK, GREY, RNC, VGGC, YEC = "#2a78d6", "#0b3d73", "#8c8c8c", "#1baf7a", "#8a5a2b", "#b22222"
D = json.load(open("r12/r12_summary.json")); F = D["fits"]; GR = np.array(D["grid"])
CFG = json.load(open("paper_cfg.json")); MODELS = CFG["main"] + CFG["paug_baselines"]
NAME = dict(CFG["names"]); NAME["prismr+paug"] = "PRISM-Net"
sig = lambda b, x: 1 / (1 + np.exp(-(b[0] + b[1] * np.log(x))))
fin = lambda v: v is not None and np.isfinite(v)

fig, axs = plt.subplots(1, 3, figsize=(6.5, 2.45), gridspec_kw=dict(wspace=0.6, width_ratios=[1, 1.05, 1.0]))

# (a) whole-radiograph POD in mm
ax = axs[0]; ax.set_xscale("log"); ax.set_xlim(GR[0], GR[-1]); ax.set_ylim(0, 1.02)
ax.set_xticks([1, 3, 10]); ax.set_xticklabels(["1", "3", "10"]); ax.minorticks_off()
ax.axhline(0.9, color="#bbbbbb", lw=0.6, ls=":", zorder=0)
for key, c, ls, lab in (("prismr+paug|frozen|H1", GREY, "--", "frozen"), ("prismr+paug|caa|H1", BLUE, "-", "CAA"),
                        ("prismr+paug|caa|H2", DARK, "-.", "CAA + refer"), ("yolo11l_seg|supervised|det", YEC, "-", "supervised")):
    v = F[key]
    if key.endswith("caa|H1") or key.endswith("caa|H2"): ax.fill_between(GR, v["lo"], v["hi"], color=c, alpha=0.14, lw=0)
    ax.plot(GR, v["curve"], color=c, ls=ls, lw=1.4, label=lab)
ax.set_xlabel("defect size $d$ (mm)"); ax.set_title("(a) POD on the scan", loc="left", fontsize=8)
ax.set_ylabel("probability of detection")
ax.set_ylim(0.4, 1.02)
ax.legend(loc="lower right", bbox_to_anchor=(1.03, 0.0), frameon=False, handlelength=1.5, borderaxespad=0.1, labelspacing=0.2, fontsize=7.0)

# (b) operating curves on the scan
ax = axs[1]; ax.set_title("(b) threshold sweep", loc="left", fontsize=8)
for key, lab, c in (("prismr+paug", "PRISM-Net", BLUE), ("resnet18", "ResNet-18", RNC), ("vgg11_bn", "VGG-11", VGGC)):
    oc = D["operating_curve"][key]; x = [r["fi100"] for r in oc]; y = [r["pod"] * 100 for r in oc]
    ax.plot(x, y, "-o", color=c, lw=1.4, ms=1.8)
    pos = {"prismr+paug": (x[0], y[0] + 3, "left"), "resnet18": (x[-1] + 0.05, y[-1] - 5, "left"), "vgg11_bn": (x[-1] - 0.05, y[-1] - 5, "right")}[key]
    ax.text(pos[0], pos[1], lab, color=c, fontsize=7.0, ha=pos[2], va="center")
    v = F[f"{key}|caa|H2"]; ax.scatter(v["fi100"], v["pod_all"] * 100, color=c, marker="s", s=14, zorder=4)
vo = F["yolo11l_seg|supervised|det"]
# supervised detector: detection-score sweep (r12_yolo_curve.py); star = pre-specified score 0.25
YC = json.load(open("r12/yolo_curve.json"))["curve"]
ax.plot([r["fi100"] for r in YC], [r["pod"] * 100 for r in YC], "-o", color=YEC, lw=1.4, ms=1.8, zorder=4)
ax.scatter(vo["fi100"], vo["pod_all"] * 100, color=YEC, marker="*", s=55, zorder=5)
ax.text(0.42, 68, "supervised", color=YEC, fontsize=7.2, ha="left", va="center")
ax.plot([], [], "-o", color=GREY, lw=1.2, ms=2, label="tile threshold $t$"); ax.plot([], [], "s", color=GREY, ms=4, label="accept/refer")
ax.set_xlabel("false indications / 100 mm"); ax.set_ylabel("defect-level POD (%)"); ax.set_ylim(20, 102); ax.set_xlim(0, 3.6)
ax.legend(loc="lower right", frameon=False, handlelength=1.4, borderaxespad=0.1)

# (c) a90 vs false indications, fifteen models with CAA
ax = axs[2]; ax.set_title("(c) $a_{90}$, fifteen models, CAA", loc="left", fontsize=8)
for m in MODELS:
    v = F[f"{m}|caa|H1"]; hl = m == "prismr+paug"
    c = BLUE if hl else (RNC if m == "resnet18" else (VGGC if m == "vgg11_bn" else GREY))
    if fin(v["a90"]):
        top = v["a90_95"] if fin(v["a90_95"]) else 3.0
        ax.plot([v["fi100"], v["fi100"]], [v["a90"], min(top, 3.0)], color=c, lw=0.8, alpha=0.8, zorder=2)
        ax.scatter(v["fi100"], v["a90"], s=24 if hl else 11, color=c, zorder=3, linewidths=0)
    else:
        ax.scatter(v["fi100"], 2.95, s=12, marker="^", facecolors="white", edgecolors=c, linewidths=0.8, zorder=3)
ax.set_yscale("log"); ax.set_ylim(1.0, 3.3); ax.set_yticks([1.0, 1.5, 2.0, 3.0]); ax.set_yticklabels(["1.0", "1.5", "2.0", "3.0"])
ax.minorticks_off(); ax.set_xlim(1.1, 3.1); ax.set_xlabel("false indications / 100 mm"); ax.set_ylabel("$a_{90}$ (mm), bar to $a_{90/95}$")
v = F["prismr+paug|caa|H1"]; ax.text(v["fi100"] + 0.05, v["a90"] * 0.93, "PRISM-Net", color=BLUE, fontsize=7.4, fontweight="bold", ha="left", va="top")
fig.savefig(FIG + "fig_scan.pdf", bbox_inches="tight"); fig.savefig(FIG + "fig_scan.png", bbox_inches="tight", dpi=220)

# ------------------------------------------------------------------ table and macros
f2 = lambda x: "n.r." if not fin(x) else (f"{x:.2f}" if x < 10 else f"{x:.0f}")
rows = [("prismr+paug", "frozen", "H1", "PRISM-Net, frozen"), ("prismr+paug", "caa", "H1", "PRISM-Net, CAA"),
        ("prismr+paug", "caa", "H2", "PRISM-Net, CAA + refer"), ("resnet18", "caa", "H1", "ResNet-18, CAA"),
        ("vgg11_bn", "caa", "H1", "VGG-11, CAA"), ("yolo11l_seg", "supervised", "det", "YOLO11l-seg (supervised)")]
t = ["\\footnotesize", "\\setlength{\\tabcolsep}{3.5pt}", "\\begin{tabular}{@{}lcccccc@{}}", "\\toprule",
     "Model & POD (\\%) & $a_{90}$ (mm) & $a_{90/95}$ (mm) & False ind. per 100 mm & Tile FCR (\\%) & Films detected (\\%)\\\\", "\\midrule"]
for m, c, h, lab in rows:
    v = F[f"{m}|{c}|{h}"]; fcr = "--" if v.get("fcr") is None else f"{v['fcr']*100:.1f}"
    an95 = f2(v['a90_95']) if fin(v['a90']) else "n.r."
    t.append(f"{lab} & {v['pod_all']*100:.1f} & {f2(v['a90'])} & {an95} & {v['fi100']:.1f} & {fcr} & {v['film_det']*100:.0f}\\\\")
    if lab.startswith("PRISM-Net, CAA +"): t.append("\\midrule")
t += ["\\bottomrule", "\\end{tabular}"]
open(TEX + "tab_scan.tex", "w").write("\n".join(t) + "\n")
P = lambda k: F[k]

s = ["\\footnotesize", "\\begin{tabular}{@{}lcccccc@{}}", "\\toprule",
     " & \\multicolumn{3}{c}{Frozen} & \\multicolumn{3}{c}{CAA}\\\\", "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
     "Model & $a_{90}$ & False ind. & Films & $a_{90}$ & False ind. & Films\\\\", "\\midrule"]
for m in MODELS:
    a0, a1 = F[f"{m}|frozen|H1"], F[f"{m}|caa|H1"]
    if m == "resnet18+paug": s.append("\\midrule")
    s.append(f"{NAME[m]} & {f2(a0['a90'])} & {a0['fi100']:.1f} & {a0['film_det']*100:.0f} & {f2(a1['a90'])} & {a1['fi100']:.1f} & {a1['film_det']*100:.0f}\\\\")
s += ["\\bottomrule", "\\end{tabular}"]
open(TEX + "supp_tab_scan.tex", "w").write("\n".join(s) + "\n")

G1 = json.load(open("r12/g1.json"))
num = {"ScNFilms": str(D["n_films"]), "ScNTargetsAll": str(D["n_targets_all"]), "ScNTilesGate": str(G1["n_tiles"]), "ScGateMad": f"{G1['median_mad']:.1f}", "ScGateAgree": f"{G1['agreement']*100:.1f}", "ScNTargets": str(D["n_targets"]), "ScNTiles": f"{D['n_tiles']:,}".replace(",", "\\,"),
       "ScNTilesFree": f"{D['n_tiles_annfree']:,}".replace(",", "\\,"), "ScWeldM": f"{D['weld_length_m']:.0f}",
       "ScDMin": f"{D['d_mm_range'][0]:.1f}", "ScDMax": f"{D['d_mm_range'][1]:.0f}", "ScDMed": f"{D['d_mm_quartiles'][1]:.1f}",
       "Pitch": "0.043", "PitchLo": "0.0415", "PitchHi": "0.046",
       "ScPrPod": f"{P('prismr+paug|caa|H1')['pod_all']*100:.1f}", "ScPrA": f"{P('prismr+paug|caa|H1')['a90']:.1f}", "ScPrAn": f"{P('prismr+paug|caa|H1')['a90_95']:.1f}",
       "ScPrFi": f"{P('prismr+paug|caa|H1')['fi100']:.1f}", "ScPrFcr": f"{P('prismr+paug|caa|H1')['fcr']*100:.0f}", "ScPrFilm": f"{P('prismr+paug|caa|H1')['film_det']*100:.0f}",
       "ScPrFzPod": f"{P('prismr+paug|frozen|H1')['pod_all']*100:.1f}", "ScPrFzFi": f"{P('prismr+paug|frozen|H1')['fi100']:.1f}",
       "ScPrHA": f"{P('prismr+paug|caa|H2')['a90']:.1f}", "ScPrHAn": f"{P('prismr+paug|caa|H2')['a90_95']:.1f}", "ScPrHPod": f"{P('prismr+paug|caa|H2')['pod_all']*100:.1f}", "ScPrHFi": f"{P('prismr+paug|caa|H2')['fi100']:.1f}",
       "ScRnA": f"{P('resnet18|caa|H1')['a90']:.1f}", "ScRnFi": f"{P('resnet18|caa|H1')['fi100']:.1f}", "ScVgA": f"{P('vgg11_bn|caa|H1')['a90']:.1f}",
       "ScYoloPod": f"{P('yolo11l_seg|supervised|det')['pod_all']*100:.1f}", "ScYoloFi": f"{P('yolo11l_seg|supervised|det')['fi100']:.1f}", "ScYoloFilm": f"{P('yolo11l_seg|supervised|det')['film_det']*100:.0f}",
       "ScComPod": f"{P('prismr+paug|caa|commission')['pod_all']*100:.0f}", "ScComFi": f"{P('prismr+paug|caa|commission')['fi100']:.1f}", "ScComFilm": f"{P('prismr+paug|caa|commission')['film_det']*100:.0f}",
       "ScComT": f"{P('prismr+paug|caa|commission')['t_median']:.2f}", "ScComFcr": f"{P('prismr+paug|caa|commission')['fcr']*100:.0f}",
       "ScMmA": f"{117*0.043:.1f}", "ScMmAn": f"{153*0.043:.1f}", "ScMmHA": f"{32*0.043:.1f}", "ScMmHAn": f"{40*0.043:.1f}", "ScMmALo": f"{117*0.0415:.1f}", "ScMmAHi": f"{117*0.046:.1f}",
       "ScMmDMin": f"{10*0.043:.1f}", "ScMmDMax": f"{256*0.043:.0f}", "ScMmDMed": f"{76*0.043:.1f}", "ScMmRnA": f"{147*0.043:.1f}", "ScMmNextAn": f"{160*0.043:.1f}",
       "ScPrHIVA": f"{0.81:.2f}"}
open(TEX + "numbers_scan.tex", "w").write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in num.items()))
print(num)
