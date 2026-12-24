"""Figure, tables and macros for R13 (commissioned whole-radiograph inspection). Run from the work directory:
    FIG_OUT=<latex>/figs/ TEX_OUT=<latex>/ python make_r13_figs.py"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
FIG = os.environ.get("FIG_OUT", "../latex/figs/"); TEX = os.environ.get("TEX_OUT", "../latex/")
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 8.5, "axes.linewidth": 0.6, "axes.labelsize": 8.5,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.2, "mathtext.fontset": "dejavuserif",
                     "axes.spines.top": False, "axes.spines.right": False})
BLUE, DARK, GREY, RNC, YEC, LF = "#2a78d6", "#0b3d73", "#8c8c8c", "#1baf7a", "#b22222", "#9ec5ef"
D = json.load(open("r13/r13_summary.json")); F = D["fits"]; Cv = D["curves"]
R12 = json.load(open("r12/r12_summary.json")); G = np.array(R12["grid"]); Y = R12["fits"]["yolo11l_seg|supervised|det"]
LFc = R12["operating_curve"]["prismr+paug"]; LFp = R12["fits"]["prismr+paug|caa|H1"]
fig, axs = plt.subplots(1, 3, figsize=(6.5, 2.45), gridspec_kw=dict(wspace=0.55, width_ratios=[1, 1.1, 0.9]))
# (a) POD vs size at the calibrated operating point
ax = axs[0]; ax.set_xscale("log"); ax.set_xlim(G[0], G[-1]); ax.set_ylim(0.3, 1.02); ax.axhline(0.9, color="#bbbbbb", lw=0.6, ls=":", zorder=0)
for key, c, ls, lab in (("prismr+paug|b5|S|cons", BLUE, "-", "79 labels, scan-aware"), ("prismr+paug|b5|T|cons", LF, "-", "79 labels, tiles only")):
    v = F[key]; ax.fill_between(G, v["lo"], v["hi"], color=c, alpha=0.15 if "S" in key else 0.0, lw=0); ax.plot(G, v["curve"], color=c, lw=1.5, ls=ls, label=lab)
ax.plot(G, Y["curve"], color=YEC, lw=1.3, label="supervised detector")
ax.set_xticks([1, 3, 10]); ax.set_xticklabels(["1", "3", "10"]); ax.minorticks_off()
ax.set_xlabel("defect size $d$ (mm)"); ax.set_ylabel("probability of detection"); ax.set_title("(a) POD at the set threshold", loc="left", fontsize=8)
ax.legend(loc="lower left", frameon=False, handlelength=1.4, borderaxespad=0.1, labelspacing=0.2, fontsize=6.8)
# (b) operating curves on the test films
ax = axs[1]; ax.set_title("(b) operating curves", loc="left", fontsize=8)
for key, c, lab in (("prismr+paug|b5|S|cons", BLUE, "PRISM-Net, scan"), ("prismr+paug|b5|T|cons", LF, "PRISM-Net, tiles"), ("resnet18|b5|S|cons", RNC, "ResNet-18, scan")):
    cur = [r for r in Cv[key] if r["fcr"] < 0.5]; ax.plot([r["fi100"] for r in cur], [r["pod"] * 100 for r in cur], "-", color=c, lw=1.3, label=lab)
    v = F[key]; ax.scatter(v["fi100"], v["pod_all"] * 100, color=c, s=16, zorder=4, edgecolors="black", linewidths=0.4)
cur = [r for r in LFc if r["fcr"] < 0.5]; ax.plot([r["fi100"] for r in cur], [r["pod"] * 100 for r in cur], ":", color=GREY, lw=1.2, label="no labels")
YC = json.load(open("r12/yolo_curve.json"))["curve"]   # supervised detector: detection-score sweep (r12_yolo_curve.py)
ax.plot([r["fi100"] for r in YC], [r["pod"] * 100 for r in YC], "-", color=YEC, lw=1.3, label="supervised")
ax.scatter(Y["fi100"], Y["pod_all"] * 100, color=YEC, marker="*", s=50, zorder=5)
ax.set_xlim(0, 3.5); ax.set_ylim(0, 100); ax.set_xlabel("false indications / 100 mm"); ax.set_ylabel("defect-level POD (%)")
ax.legend(loc="lower right", bbox_to_anchor=(1.04, 0.0), frameon=False, handlelength=1.3, borderaxespad=0.1, labelspacing=0.2, fontsize=6.6)
# (c) POD by class at the set threshold
ax = axs[2]; ax.set_title("(c) POD by defect class", loc="left", fontsize=8)
labs = ["PO", "LP", "CR"]; x = np.arange(3); w = 0.26
for i, (key, c, lab) in enumerate((("prismr+paug|b5|S|cons", BLUE, "scan-aware"), ("prismr+paug|b5|T|cons", LF, "tiles only"))):
    v = F[key]["pod_cls"]; ax.bar(x + (i - 1) * w, [v[k] * 100 for k in ("1", "2", "3")], w, color=c, label=lab)
ax.bar(x + w, [Y["pod_cls"][k] * 100 for k in ("1", "2", "3")], w, color=YEC, label="supervised")
ax.set_xticks(x); ax.set_xticklabels(labs); ax.set_ylabel("POD (%)")
ax.set_ylim(0, 128); ax.set_yticks([0, 20, 40, 60, 80, 100])
ax.legend(loc="upper center", ncol=1, frameon=False, fontsize=6.4, handlelength=1.0, borderaxespad=0.0, labelspacing=0.1, bbox_to_anchor=(0.62, 1.0))
fig.savefig(FIG + "fig_commission.pdf", bbox_inches="tight"); fig.savefig(FIG + "fig_commission.png", bbox_inches="tight", dpi=220)
# ------------------------------------------------------------------ main table
def row(lab, nl, v, film=None):
    pc = v["pod_cls"]
    return (f"{lab} & {nl} & {v['pod_all']*100:.1f} & {pc['1']*100:.0f} / {pc['2']*100:.0f} / {pc['3']*100:.0f} & {v['fi100']:.2f} & "
            + (f"{v['fcr']*100:.1f}" if v.get("fcr") is not None else "--") + f" & {v['film_det']*100:.0f}\\\\")
lf = dict(pod_all=LFp["pod_all"], pod_cls=LFp["pod_cls"], fi100=LFp["fi100"], fcr=LFp["fcr"], film_det=LFp["film_det"])
t = ["\\footnotesize", "\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{@{}lcccccc@{}}", "\\toprule",
     "Procedure & Labeled radiographs & POD (\\%) & PO / LP / CR (\\%) & False ind. per 100 mm & Tile FCR (\\%) & Films (\\%)\\\\", "\\midrule",
     row("PRISM-Net, CAA (no labels)", "0", lf),
     row("PRISM-Net, tiles only", "79", F["prismr+paug|b5|T|cons"]), row("PRISM-Net, scan-aware", "79", F["prismr+paug|b5|S|cons"]),
     row("PRISM-Net, tiles only", "317", F["prismr+paug|b20|T|cons"]), row("PRISM-Net, scan-aware", "317", F["prismr+paug|b20|S|cons"]),
     row("ResNet-18, scan-aware", "79", F["resnet18|b5|S|cons"]), row("ResNet-18 + PAug, scan-aware", "79", F["resnet18+paug|b5|S|cons"]),
     "\\midrule", row("YOLO11l-seg (supervised)", "1\\,522", dict(Y, fcr=None)), "\\bottomrule", "\\end{tabular}"]
open(TEX + "tab_commission.tex", "w").write("\n".join(t) + "\n")
# ------------------------------------------------------------------ supplement table: all arms, both rules
s = ["\\footnotesize", "\\begin{tabular}{@{}llcccccc@{}}", "\\toprule",
     "Model & Labels & Arm & Rule & $t$ & POD (\\%) & False ind. per 100 mm & Films (\\%)\\\\", "\\midrule"]
NM = {"prismr+paug": "PRISM-Net", "resnet18": "ResNet-18", "resnet18+paug": "ResNet-18 + PAug"}
for m in NM:
    for b, nl in ((5, 79), (20, 317)):
        for arm in ("T", "S"):
            for rule in ("raw", "cons"):
                v = F.get(f"{m}|b{b}|{arm}|{rule}", {})
                if v.get("t") is None: s.append(f"{NM[m]} & {nl} & {arm} & {rule} & -- & \\multicolumn{{3}}{{c}}{{no threshold meets the specification}}\\\\"); continue
                s.append(f"{NM[m]} & {nl} & {'scan-aware' if arm == 'S' else 'tiles'} & {'consensus' if rule == 'cons' else 'raw'} & {v['t']:.2f} & {v['pod_all']*100:.1f} & {v['fi100']:.2f} & {v['film_det']*100:.0f}\\\\")
    if m != "resnet18+paug": s.append("\\midrule")
s += ["\\bottomrule", "\\end{tabular}"]
open(TEX + "supp_tab_commission.tex", "w").write("\n".join(s) + "\n")
# ------------------------------------------------------------------ macros
P = F["prismr+paug|b5|S|cons"]; Pt = F["prismr+paug|b5|T|cons"]; P20 = F["prismr+paug|b20|S|cons"]; P20t = F["prismr+paug|b20|T|cons"]
cur = Cv["prismr+paug|b5|S|cons"]; at_y = [r for r in cur if r["fi100"] <= Y["fi100"] and r["fcr"] < 0.5]; aty = max(at_y, key=lambda r: r["pod"])
C = D["cmp"]; cr = lambda k: C[k]
G2 = lambda arr, x: float(np.interp(x, G, arr))
num = {"CmNCal": str(D["n_cal_films"]), "CmCalM": f"{D['cal_weld_m']:.0f}", "CmNCalWin": f"{D['n_cal_windows']:,}".replace(",", "\\,"),
       "CmPod": f"{P['pod_all']*100:.1f}", "CmFi": f"{P['fi100']:.2f}", "CmFcr": f"{P['fcr']*100:.1f}", "CmFilm": f"{P['film_det']*100:.0f}", "CmT": f"{P['t']:.2f}",
       "CmPodT": f"{Pt['pod_all']*100:.1f}", "CmFiT": f"{Pt['fi100']:.2f}", "CmFilmT": f"{Pt['film_det']*100:.0f}",
       "CmPodTw": f"{P20['pod_all']*100:.1f}", "CmFiTw": f"{P20['fi100']:.2f}", "CmPodTwT": f"{P20t['pod_all']*100:.1f}",
       "CmDST": f"{cr('prismr+paug|b5|S|cons - prismr+paug|b5|T|cons')['d']*100:.1f}", "CmDSTlo": f"{cr('prismr+paug|b5|S|cons - prismr+paug|b5|T|cons')['lo']*100:.1f}", "CmDSThi": f"{cr('prismr+paug|b5|S|cons - prismr+paug|b5|T|cons')['hi']*100:.1f}",
       "CmDSTtw": f"{cr('prismr+paug|b20|S|cons - prismr+paug|b20|T|cons')['d']*100:.1f}", "CmDSTtwlo": f"{cr('prismr+paug|b20|S|cons - prismr+paug|b20|T|cons')['lo']*100:.1f}", "CmDSTtwhi": f"{cr('prismr+paug|b20|S|cons - prismr+paug|b20|T|cons')['hi']*100:.1f}",
       "CmDRn": f"{cr('prismr+paug|b5|S|cons - resnet18|b5|S|cons')['d']*100:+.1f}", "CmDRnlo": f"{cr('prismr+paug|b5|S|cons - resnet18|b5|S|cons')['lo']*100:.1f}", "CmDRnhi": f"{cr('prismr+paug|b5|S|cons - resnet18|b5|S|cons')['hi']*100:.1f}",
       "CmDRnRaw": f"{cr('prismr+paug|b5|S|raw - resnet18|b5|S|raw')['d']*100:+.1f}", "CmDRnRawlo": f"{cr('prismr+paug|b5|S|raw - resnet18|b5|S|raw')['lo']*100:.1f}", "CmDRnRawhi": f"{cr('prismr+paug|b5|S|raw - resnet18|b5|S|raw')['hi']*100:.1f}",
       "CmPO": f"{P['pod_cls']['1']*100:.0f}", "CmLP": f"{P['pod_cls']['2']*100:.0f}", "CmCR": f"{P['pod_cls']['3']*100:.0f}",
       "CmPodOne": f"{G2(P['curve'], 1):.2f}", "CmPodFive": f"{G2(P['curve'], 5):.2f}",
       "CmAtYPod": f"{aty['pod']*100:.0f}", "CmAtYFi": f"{aty['fi100']:.2f}", "CmAtYT": f"{aty['t']:.2f}",
       "CmYoloCR": f"{Y['pod_cls']['3']*100:.0f}"}
# supervised detector operating curve (score sweep, r12_yolo_curve.py): POD at the commissioned false-indication rate
_yx = np.array([r["fi100"] for r in YC])[::-1]; _yy = np.array([r["pod"] for r in YC])[::-1]
num["CmYoloAtCm"] = f"{np.interp(F['prismr+paug|b5|S|cons']['fi100'], _yx, _yy)*100:.0f}"
num["CmYoloMaxFi"] = f"{max(r['fi100'] for r in YC):.1f}"; num["CmYoloMaxPod"] = f"{max(r['pod'] for r in YC)*100:.0f}"
open(TEX + "numbers_commission.tex", "w").write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in num.items()))
print(num)
