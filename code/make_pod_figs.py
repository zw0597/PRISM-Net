"""Figure, tables and macros for the POD analysis (R11), from pod_summary.json / pod_sizes.json written by pod_analysis.py.
Run from the work directory:  FIG_OUT=<latex>/figs/ TEX_OUT=<latex>/ python make_pod_figs.py"""
import json, os, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG = os.environ.get("FIG_OUT", "../latex/figs/"); TEX = os.environ.get("TEX_OUT", "../latex/")
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 8.5, "axes.linewidth": 0.6,
                     "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.6,
                     "mathtext.fontset": "dejavuserif", "axes.spines.top": False, "axes.spines.right": False})
BLUE, DARK, GREY, RNC, VGGC = "#2a78d6", "#0b3d73", "#8c8c8c", "#1baf7a", "#8a5a2b"
D = json.load(open("pod_summary.json")); Z = json.load(open("pod_sizes.json")); F = D["fits"]
CFG = json.load(open("paper_cfg.json")); MODELS = CFG["main"] + CFG["paug_baselines"]
NAME = dict(CFG["names"]); NAME["prismr+paug"] = "PRISM-Net"
MM = 0.043
G = np.array(D["grid"]) * MM; AMAX = D["a_max"] * MM
fin = lambda v: v is not None and np.isfinite(v)

# empirical hit rates in size bins (CAA, detection), same tiles and hit definition as pod_analysis.py
S = np.load("swrd/swrd_tiles80.npz"); Y = S["y"]
idx = np.array([int(k) for k in Z["size_px"]]); a = np.array([float(Z["size_px"][k]) for k in Z["size_px"]]) * MM
P9 = np.load("swrd/swrd_probs_r9.npz")
hit = np.mean([(Pf.argmax(1) != 0) for Pf in P9["prismr+paug|caa"]], 0)[idx]
edges = np.exp(np.linspace(np.log(a.min()), np.log(a.max() + 1e-6), 9))
bx, by, bn = [], [], []
for i in range(8):
    m = (a >= edges[i]) & (a < edges[i + 1])
    if m.sum() >= 15: bx.append(math.exp(np.log(a[m]).mean())); by.append(hit[m].mean()); bn.append(int(m.sum()))

fig, axs = plt.subplots(1, 3, figsize=(6.3, 2.45), gridspec_kw=dict(wspace=0.42, width_ratios=[1, 1, 1.05]))


def podax(ax, title):
    ax.set_xscale("log"); ax.set_xlim(G[0], G[-1]); ax.set_ylim(0, 1.02)
    ax.set_xticks([0.5, 1, 3, 10]); ax.set_xticklabels(["0.5", "1", "3", "10"]); ax.minorticks_off()
    ax.axhline(0.9, color="#bbbbbb", lw=0.6, ls=":", zorder=0)
    ax.set_xlabel("defect size $d$ (mm)"); ax.set_title(title, loc="left", fontsize=8.5)


# (a) PRISM-Net: frozen vs CAA, detection and decision layer
ax = axs[0]; podax(ax, "(a) PRISM-Net")
for key, c, ls, lab in (("prismr+paug|frozen|H1", GREY, "--", "frozen"), ("prismr+paug|caa|H1", BLUE, "-", "CAA"),
                        ("prismr+paug|caa|H2", DARK, "-.", "CAA + refer")):
    v = F[key]
    if key.endswith("caa|H1") or key.endswith("caa|H2"):
        ax.fill_between(G, v["lo"], v["hi"], color=c, alpha=0.15, lw=0)
    ax.plot(G, v["curve"], color=c, ls=ls, lw=1.5, label=lab)
ax.scatter(bx, by, s=10, color=BLUE, zorder=4, linewidths=0)
v = F["prismr+paug|caa|H1"]; ax.plot([v["a90"] * MM, v["a90"] * MM], [0.42, 0.9], color=BLUE, lw=0.7, ls=":")
ax.text(v["a90"] * MM * 0.93, 0.36, "$a_{90}$", color=BLUE, ha="right", fontsize=8)
ax.set_ylabel("probability of detection"); ax.legend(loc="lower right", frameon=False, handlelength=1.6, borderaxespad=0.1,
                                                     bbox_to_anchor=(1.03, 0.0), labelspacing=0.3)

# (b) CAA detection: PRISM-Net vs ResNet-18 vs VGG-11
ax = axs[1]; podax(ax, "(b) CAA, detection")
for m, c in (("vgg11_bn", VGGC), ("resnet18", RNC), ("prismr+paug", BLUE)):
    v = F[f"{m}|caa|H1"]
    if m == "prismr+paug": ax.fill_between(G, v["lo"], v["hi"], color=c, alpha=0.15, lw=0)
    ax.plot(G, v["curve"], color=c, lw=1.5 if m == "prismr+paug" else 1.1, label=f"{NAME[m]} ({v['a90']*MM:.1f})")
ax.legend(loc="lower right", frameon=False, title="$a_{90}$ (mm)", title_fontsize=7.6, handlelength=1.4, borderaxespad=0.2)

# (c) a90 vs false-call rate, fifteen models with CAA (detection); frozen models do not reach a90
ax = axs[2]; ax.set_title("(c) all models, CAA", loc="left", fontsize=8.5)
for m in MODELS:
    v = F[f"{m}|caa|H1"]; x = v["fcr"] * 100; hl = m == "prismr+paug"
    c = BLUE if hl else (RNC if m == "resnet18" else (VGGC if m == "vgg11_bn" else GREY))
    if fin(v["a90"]):
        top = min(v["a90_95"] * MM, 11.0) if fin(v["a90_95"]) else 11.0
        ax.plot([x, x], [v["a90"], top], color=c, lw=0.8, alpha=0.8, zorder=2)
        if not fin(v["a90_95"]): ax.annotate("", (x, 11.7), (x, 10.7), arrowprops=dict(arrowstyle="-|>", color=c, lw=0.8, mutation_scale=6))
        ax.scatter(x, v["a90"] * MM, s=26 if hl else 12, color=c, zorder=5, linewidths=0)
    else:
        ax.scatter(x, 12.1, s=14, marker="^", facecolors="white", edgecolors=c, linewidths=0.8, zorder=3)
ax.axhline(AMAX, color="#bbbbbb", lw=0.6, ls=":")
v = F["prismr+paug|caa|H1"]; ax.text(v["fcr"] * 100 + 1.6, v["a90"] * MM, "PRISM-Net", color=BLUE, fontsize=7.6, ha="left", va="center", fontweight="bold")
ax.set_xlim(18, 66); ax.set_ylim(3.4, 12.8); ax.set_yticks([4, 6, 8, 10, 12])
ax.set_xlabel("false-call rate (%)"); ax.set_ylabel("$a_{90}$ (mm), bar to $a_{90/95}$")
fig.savefig(FIG + "fig_pod.pdf", bbox_inches="tight"); fig.savefig(FIG + "fig_pod.png", bbox_inches="tight", dpi=220)

# ------------------------------------------------------------------ tables and macros
f1 = lambda x: f"{x*MM:.1f}" if fin(x) else "n.r."
def row(m, cond, h):
    v = F[f"{m}|{cond}|{h}"]
    return (f"{v['pod_all']*100:.1f} & {f1(v['a90'])} & {f1(v['a90_95'])} & {v['fcr']*100:.1f} [{v['fcr_lo']*100:.1f}, {v['fcr_hi']*100:.1f}]")
t = ["\\footnotesize", "\\setlength{\\tabcolsep}{4pt}", "\\begin{tabular}{@{}llcccc@{}}", "\\toprule",
     "Decision & Model & POD (\\%) & $a_{90}$ (mm) & $a_{90/95}$ (mm) & False calls (\\%) [95\\% CI]\\\\", "\\midrule"]
for h, hl in (("H1", "Detection"), ("H2", "Accept/refer")):
    for cond, cl in (("frozen", "frozen"), ("caa", "CAA")):
        for k, m in enumerate(("prismr+paug", "resnet18", "vgg11_bn")):
            lab = f"{hl}, {cl}" if k == 0 else ""
            t.append(f"{lab} & {NAME[m]} & {row(m, cond, h)}\\\\")
        if not (h == "H2" and cond == "caa"): t.append("\\addlinespace[2pt]")
t += ["\\bottomrule", "\\end{tabular}"]
open(TEX + "tab_pod.tex", "w").write("\n".join(t) + "\n")
s = ["\\footnotesize", "\\begin{tabular}{@{}lcccccc@{}}", "\\toprule",
     " & \\multicolumn{3}{c}{Frozen} & \\multicolumn{3}{c}{CAA}\\\\", "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
     "Model & $a_{90}$ & $a_{90/95}$ & False calls (\\%) & $a_{90}$ & $a_{90/95}$ & False calls (\\%)\\\\", "\\midrule"]
for m in MODELS:
    a0, a1 = F[f"{m}|frozen|H1"], F[f"{m}|caa|H1"]
    if m == "resnet18+paug": s.append("\\midrule")
    s.append(f"{NAME[m]} & {f1(a0['a90'])} & {f1(a0['a90_95'])} & {a0['fcr']*100:.1f} & {f1(a1['a90'])} & {f1(a1['a90_95'])} & {a1['fcr']*100:.1f}\\\\")
s += ["\\bottomrule", "\\end{tabular}"]
open(TEX + "supp_tab_pod.tex", "w").write("\n".join(s) + "\n")
C = D["cmp"]; P = lambda k: F[k]
fz = [F[f"{m}|frozen|H1"] for m in MODELS]; ca = [F[f"{m}|caa|H1"] for m in MODELS]
num = {"PodNDef": f"{D['n_defect']:,}".replace(",", "\\,"), "PodNRad": str(D["n_rad_def"]), "PodNSnd": str(D["n_sound"]),
       "PodAMin": f"{D['a_min']:.0f}", "PodAMax": f"{D['a_max']:.0f}", "PodAMed": f"{D['size_quartiles'][1]:.0f}",
       "PodFzFcrLo": f"{min(v['fcr'] for v in fz)*100:.0f}", "PodFzFcrHi": f"{max(v['fcr'] for v in fz)*100:.0f}",
       "PodFzNR": str(sum(not fin(v["a90"]) for v in fz)),
       "PodPrFzFcr": f"{P('prismr+paug|frozen|H1')['fcr']*100:.1f}", "PodPrCaFcr": f"{P('prismr+paug|caa|H1')['fcr']*100:.1f}",
       "PodPrCaA": f"{P('prismr+paug|caa|H1')['a90']:.0f}", "PodPrCaAn": f"{P('prismr+paug|caa|H1')['a90_95']:.0f}",
       "PodRnCaA": f"{P('resnet18|caa|H1')['a90']:.0f}", "PodVgCaA": f"{P('vgg11_bn|caa|H1')['a90']:.0f}",
       "PodRnCaAn": f1(P('resnet18|caa|H1')['a90_95']), "PodVgCaAn": f1(P('vgg11_bn|caa|H1')['a90_95']),
       "PodDRn": f"{-C['H1|caa|prism-resnet18|a90']['d']:.0f}", "PodDRnCI": f"[{-C['H1|caa|prism-resnet18|a90']['hi']:.0f}, {-C['H1|caa|prism-resnet18|a90']['lo']:.0f}]",
       "PodDVg": f"{-C['H1|caa|prism-vgg11_bn|a90']['d']:.0f}", "PodDVgCI": f"[{-C['H1|caa|prism-vgg11_bn|a90']['hi']:.0f}, {-C['H1|caa|prism-vgg11_bn|a90']['lo']:.0f}]",
       "PodNextAn": f"{sorted(v['a90_95'] for k, v in zip(MODELS, ca) if k != 'prismr+paug' and fin(v['a90_95']))[0]:.0f}",
       "PodCaNR": str(sum(not fin(v['a90_95']) for v in ca)),
       "PodPrHA": f"{P('prismr+paug|caa|H2')['a90']:.0f}", "PodPrHAn": f"{P('prismr+paug|caa|H2')['a90_95']:.0f}",
       "PodPrHPod": f"{P('prismr+paug|caa|H2')['pod_all']*100:.1f}", "PodPrHFcr": f"{P('prismr+paug|caa|H2')['fcr']*100:.1f}",
       "PodRnHFcr": f"{P('resnet18|caa|H2')['fcr']*100:.1f}", "PodVgHFcr": f"{P('vgg11_bn|caa|H2')['fcr']*100:.1f}",
       "PodPrCaPod": f"{P('prismr+paug|caa|H1')['pod_all']*100:.1f}",
       "PodPrCaPO": f"{P('prismr+paug|caa|H1')['pod_cls']['1']*100:.1f}", "PodPrCaLP": f"{P('prismr+paug|caa|H1')['pod_cls']['2']*100:.1f}",
       "PodPrCaCR": f"{P('prismr+paug|caa|H1')['pod_cls']['3']*100:.1f}"}

num.update({"PodMmA": f"{P('prismr+paug|caa|H1')['a90']*MM:.1f}", "PodMmAn": f"{P('prismr+paug|caa|H1')['a90_95']*MM:.1f}",
            "PodMmRnA": f"{P('resnet18|caa|H1')['a90']*MM:.1f}", "PodMmVgA": f"{P('vgg11_bn|caa|H1')['a90']*MM:.1f}",
            "PodMmHA": f"{P('prismr+paug|caa|H2')['a90']*MM:.1f}", "PodMmHAn": f"{P('prismr+paug|caa|H2')['a90_95']*MM:.1f}",
            "PodMmNextAn": f"{sorted(v['a90_95'] for k, v in zip(MODELS, ca) if k != 'prismr+paug' and fin(v['a90_95']))[0]*MM:.1f}",
            "PodMmALo": f"{P('prismr+paug|caa|H1')['a90']*0.0415:.1f}", "PodMmAHi": f"{P('prismr+paug|caa|H1')['a90']*0.046:.1f}",
            "PodMmDMin": f"{D['a_min']*MM:.1f}", "PodMmDMax": f"{D['a_max']*MM:.0f}", "PodMmDMed": f"{D['size_quartiles'][1]*MM:.1f}",
            "PodMmDRn": f"{(-C['H1|caa|prism-resnet18|a90']['d'])*MM:.1f}", "PodMmDRnLo": f"{(-C['H1|caa|prism-resnet18|a90']['hi'])*MM:.1f}", "PodMmDRnHi": f"{(-C['H1|caa|prism-resnet18|a90']['lo'])*MM:.1f}",
            "PodMmDVg": f"{(-C['H1|caa|prism-vgg11_bn|a90']['d'])*MM:.1f}", "PodMmDVgLo": f"{(-C['H1|caa|prism-vgg11_bn|a90']['hi'])*MM:.1f}", "PodMmDVgHi": f"{(-C['H1|caa|prism-vgg11_bn|a90']['lo'])*MM:.1f}"})
open(TEX + "numbers_pod.tex", "w").write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in num.items()))
print(num); print("bins", [(round(x), round(y, 2), n) for x, y, n in zip(bx, by, bn)])
