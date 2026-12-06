#!/usr/bin/env python3
"""Generate publication-ready Step 4 blind submission figures (PDF + 300-dpi PNG)."""
import csv, json, math, os, sys
from collections import Counter

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
import repro_config as cfg
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.3,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.8,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "legend.fontsize": 7.8,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": ":",
})

BDIR = cfg.RESULTS_DIR
FIG_DIR = cfg.FIGURES_DIR
rng = np.random.default_rng(20261210)


def cluster_boot_rate(sub_rows, col, n_boot=2000):
    if not sub_rows:
        return 0.0, 0.0, 0.0
    p = sum(int(r[col]) for r in sub_rows) / len(sub_rows)
    by_pt = {}
    for r in sub_rows:
        by_pt.setdefault(r["pointing"], []).append(int(r[col]))
    pts = list(by_pt.keys())
    if len(pts) <= 1:
        n = len(sub_rows); z = 1.96; denom = 1 + z*z/n
        cen = (p + z*z/(2*n))/denom
        half = z*math.sqrt((p*(1-p)+z*z/(4*n))/n)/denom
        return 100*p, 100*max(0, cen-half), 100*min(1, cen+half)
    arr_sum = np.array([sum(by_pt[k]) for k in pts], dtype=float)
    arr_n = np.array([len(by_pt[k]) for k in pts], dtype=float)
    idx = rng.integers(0, len(pts), size=(n_boot, len(pts)))
    rates = arr_sum[idx].sum(axis=1) / arr_n[idx].sum(axis=1)
    lo, hi = np.percentile(rates, [2.5, 97.5])
    return 100*p, 100*lo, 100*hi


def save_fig(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"{name}.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    dev_rows = list(csv.DictReader(open(os.path.join(BDIR, "blind_dev_1650_per_pulse.tsv")), delimiter="\t"))
    ho_rows = list(csv.DictReader(open(os.path.join(BDIR, "blind_heldout_750_per_pulse.tsv")), delimiter="\t"))
    rates_v4 = list(csv.DictReader(open(os.path.join(BDIR, "rate_upper_limits_v4_blind.tsv")), delimiter="\t"))
    proxy_v4 = list(csv.DictReader(open(os.path.join(BDIR, "baseline_unified_proxy_v4.tsv")), delimiter="\t"))
    dev_fp = json.load(open(os.path.join(BDIR, "dev_bg15_blind_fp.json")))
    ho_fp = json.load(open(os.path.join(BDIR, "heldout_bg15_blind_fp.json")))
    globals().update({
        "dev_rows": dev_rows, "ho_rows": ho_rows,
        "rates_v4": rates_v4, "proxy_v4": proxy_v4,
        "dev_fp": dev_fp, "ho_fp": ho_fp,
    })


    # Figure generation (only runs in main)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.8, 5.0), gridspec_kw={"width_ratios": [1.15, 1.15, 1.05]})
    widths = ["50.0", "100.0", "200.0", "350.0", "500.0"]
    wlabs = ["50 ms", "100 ms", "200 ms", "350 ms", "500 ms"]
    xw = np.arange(len(widths))
    bw = 0.35

    def plot_blind_panel(ax, rows, title_str, add_legend=True):
        v1_vals, v1_lo, v1_hi = [], [], []
        v2_vals, v2_lo, v2_hi = [], [], []
        base_pct, s4_pct, s5_pct, both_pct = [], [], [], []
        for ww in widths:
            sub = [r for r in rows if r["width_inj_ms"] == ww]
            n = len(sub)
            p1, l1, h1 = cluster_boot_rate(sub, "clear_v1")
            p2, l2, h2 = cluster_boot_rate(sub, "clear_v2")
            v1_vals.append(p1); v1_lo.append(p1 - l1); v1_hi.append(h1 - p1)
            v2_vals.append(p2); v2_lo.append(p2 - l2); v2_hi.append(h2 - p2)
            c_both_pass = sum(1 for r in sub if r["clear_v2"] == "1" and r["rescued_by"] == "NONE")
            c_s4 = sum(1 for r in sub if r["clear_v2"] == "1" and r["rescued_by"] == "S4_ONLY")
            c_s5 = sum(1 for r in sub if r["clear_v2"] == "1" and r["rescued_by"] == "S5_ONLY")
            c_bt = sum(1 for r in sub if r["clear_v2"] == "1" and r["rescued_by"] == "BOTH_S4_S5")
            base_pct.append(100.0 * c_both_pass / n)
            s4_pct.append(100.0 * c_s4 / n)
            s5_pct.append(100.0 * c_s5 / n)
            both_pct.append(100.0 * c_bt / n)

        base_pct = np.array(base_pct); s4_pct = np.array(s4_pct)
        s5_pct = np.array(s5_pct); both_pct = np.array(both_pct)

        ax.bar(xw - bw/2, v1_vals, bw, yerr=[v1_lo, v1_hi], capsize=3,
               color="#5D7EA8", alpha=0.88, edgecolor="#2C4A7A", lw=0.6, label="Blind v1 (pre-revision)")
        ax.bar(xw + bw/2, base_pct, bw, color="#D9D9D9", edgecolor="#666666", lw=0.5, label="Retained in v1 & v2")
        ax.bar(xw + bw/2, s4_pct, bw, bottom=base_pct, color="#E68A3E", edgecolor="#9E5210", lw=0.5, label="Rescued: Stage 4-v2 only")
        ax.bar(xw + bw/2, s5_pct, bw, bottom=base_pct + s4_pct, color="#2B9E68", edgecolor="#196642", lw=0.5, label="Rescued: Stage 5-v2 only")
        ax.bar(xw + bw/2, both_pct, bw, bottom=base_pct + s4_pct + s5_pct, color="#8C56A8", edgecolor="#562E6B", lw=0.5,
               yerr=[v2_lo, v2_hi], capsize=3, error_kw={"elinewidth": 1.1, "ecolor": "#222222"}, label="Rescued: Both S4 & S5")

        for i in range(len(xw)):
            ax.text(xw[i] - bw/2, v1_vals[i] + v1_hi[i] + 1.5, f"{v1_vals[i]:.1f}%",
                    ha="center", va="bottom", fontsize=7.2, color="#2C4A7A", fontweight="bold")
            ax.text(xw[i] + bw/2, v2_vals[i] + v2_hi[i] + 1.5, f"{v2_vals[i]:.1f}%",
                    ha="center", va="bottom", fontsize=7.2, color="#1F1F1F", fontweight="bold")

        ax.set_xticks(xw)
        ax.set_xticklabels(wlabs)
        ax.set_xlabel("Injected Pulse Width $W_{\\mathrm{inj}}$")
        ax.set_ylabel("Blind Clear Recovery Rate (%)")
        ax.set_ylim(0, 86)
        ax.set_title(title_str, pad=8)
        if add_legend:
            ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.1)

    d_k1 = sum(int(r["clear_v1"]) for r in dev_rows); d_k2 = sum(int(r["clear_v2"]) for r in dev_rows)
    h_k1 = sum(int(r["clear_v1"]) for r in ho_rows); h_k2 = sum(int(r["clear_v2"]) for r in ho_rows)
    plot_blind_panel(ax1, dev_rows, f"(a) Blind Dev ($N=1,650$): {d_k1} $\\to$ {d_k2} ({100*d_k1/len(dev_rows):.1f}% $\\to$ {100*d_k2/len(dev_rows):.1f}%)", True)
    plot_blind_panel(ax2, ho_rows, f"(b) Blind Held-Out ($N=750$, untouched): {h_k1} $\\to$ {h_k2} ({100*h_k1/len(ho_rows):.1f}% $\\to$ {100*h_k2/len(ho_rows):.1f}%)", False)

    # Panel (c): Review burden / False positives
    cats = ["Untouched\nDev-15", "Untouched\nHeldOut-15", "Full Survey\n(41,280 beams)"]
    xc = np.arange(len(cats))
    wc = 0.22
    raw_vals = [dev_fp["events"], ho_fp["events"], 192415]
    px_vals  = [int(proxy_v4[0]["dev15_fp_uproxy_sn8"]), int(proxy_v4[0]["ho15_fp_uproxy_sn8"]), np.nan]
    s3b_vals = [dev_fp["s3b"], ho_fp["s3b"], 14161]
    v2_vals_c = [dev_fp["s5_v2"], ho_fp["s5_v2"], 170]

    # Plot with 0 -> 0.45 floor visually annotated as "0"
    def plot_val(v):
        return 0.45 if v == 0 else v

    b_raw = ax3.bar(xc - 1.5*wc, [plot_val(v) for v in raw_vals], wc, color="#B0B8C4", edgecolor="#555555", lw=0.6, label="TX Events (blind)")
    b_s3b = ax3.bar(xc - 0.5*wc, [plot_val(v) for v in s3b_vals], wc, color="#4C72B0", alpha=0.88, edgecolor="#2C4A7A", lw=0.6, label="Stage 3b (pre-S4)")
    b_px  = ax3.bar(xc[:2] + 0.5*wc, [plot_val(v) for v in px_vals[:2]], wc, color="#C44E52", alpha=0.88, edgecolor="#7A1C20", lw=0.6, label="Unified Proxy (SN$\\geq$8)")
    b_v2  = ax3.bar(xc + 1.5*wc, [plot_val(v) for v in v2_vals_c], wc, color="#2B9E68", edgecolor="#196642", lw=0.6, label="Final v2 Human Review")

    for i, val in enumerate(raw_vals):
        ax3.text(xc[i] - 1.5*wc, plot_val(val)*1.18, f"{val:,}", ha="center", va="bottom", fontsize=6.9, rotation=0, color="#333333")
    for i, val in enumerate(s3b_vals):
        lbl = "0" if val == 0 else f"{val:,}"
        ax3.text(xc[i] - 0.5*wc, plot_val(val)*1.18, lbl, ha="center", va="bottom", fontsize=7.1, color="#2C4A7A", fontweight="bold")
    for i in range(2):
        val = px_vals[i]
        ax3.text(xc[i] + 0.5*wc, plot_val(val)*1.18, f"{val}", ha="center", va="bottom", fontsize=7.1, color="#8C1D21", fontweight="bold")
    for i, val in enumerate(v2_vals_c):
        lbl = "0" if val == 0 else f"{val}"
        ax3.text(xc[i] + 1.5*wc, plot_val(val)*1.18, lbl, ha="center", va="bottom", fontsize=7.4, color="#196642", fontweight="bold")

    ax3.set_yscale("log")
    ax3.set_ylim(0.3, 1.2e6)
    ax3.axhline(0.6, color="0.55", ls=":", lw=0.8)
    ax3.set_xticks(xc)
    ax3.set_xticklabels(cats, fontsize=8.4)
    ax3.set_ylabel("Candidate / Review Count (log scale)")
    ax3.set_title("(c) Background Review Burden & False Positives", pad=8)
    ax3.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.1)

    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "fig_main_blind_v1_v2")


    # ==============================================================================
    # 2. fig3a_stage_funnel_v1_v2 (Strictly BLIND Dev-1650)
    # ==============================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))
    stages_lbl = ["TX Det.\n(S/N$\\geq$7)", "Stage 1\nPool", "Stage 2\nSubband", "Stage 3\nMultibeam", "Stage 3b\n20s RedN", "Stage 4\nRFI/Period", "Stage 5\nBlind Clear"]
    cols_v1 = ["pass_tx", "pass_s1", "pass_s2", "pass_s3", "pass_s3b", "pass_s4_v1", "clear_v1"]
    cols_v2 = ["pass_tx", "pass_s1", "pass_s2", "pass_s3", "pass_s3b", "pass_s4_v2", "clear_v2"]

    r1, lo1, hi1 = zip(*[cluster_boot_rate(dev_rows, c) for c in cols_v1])
    r2, lo2, hi2 = zip(*[cluster_boot_rate(dev_rows, c) for c in cols_v2])
    rold, _, _ = cluster_boot_rate(dev_rows, "pass_old_baseline")
    k_old = sum(int(r["pass_old_baseline"]) for r in dev_rows)

    x = np.arange(len(stages_lbl)); w = 0.35
    ax1.bar(x - w/2, r1, w, yerr=[np.array(r1)-np.array(lo1), np.array(hi1)-np.array(r1)], capsize=3,
            color="#4C72B0", alpha=0.88, label=f"Blind v1 (Final: {r1[-1]:.2f}%, {d_k1}/1,650)")
    ax1.bar(x + w/2, r2, w, yerr=[np.array(r2)-np.array(lo2), np.array(hi2)-np.array(r2)], capsize=3,
            color="#DD8452", alpha=0.92, label=f"Blind v2 (Final: {r2[-1]:.2f}%, {d_k2}/1,650)")

    for i in range(len(x)):
        if i < 5:
            ax1.text(x[i], r2[i] + (hi2[i]-r2[i]) + 1.5, f"{r2[i]:.1f}%", ha="center", va="bottom", fontsize=7.9, color="#222222")
        else:
            ax1.text(x[i] - w/2, r1[i] + (hi1[i]-r1[i]) + 1.5, f"{r1[i]:.1f}%", ha="center", va="bottom", fontsize=7.6, color="#2C4A7A", fontweight="bold")
            ax1.text(x[i] + w/2, r2[i] + (hi2[i]-r2[i]) + 1.5, f"{r2[i]:.1f}%", ha="center", va="bottom", fontsize=7.6, color="#A84A1C", fontweight="bold")

    ax1.axhline(rold, color="#C44E52", ls="--", lw=1.6, label=f"Legacy Pipeline: {rold:.2f}% ({k_old}/1,650; v2/Legacy = {d_k2/k_old:.2f}$\\times$)")
    ax1.set_xticks(x); ax1.set_xticklabels(stages_lbl, fontsize=8.4)
    ax1.set_ylabel("Blind End-to-End Cumulative Recovery Rate (%)")
    ax1.set_ylim(0, 98); ax1.legend(loc="upper right", frameon=True, framealpha=0.93)
    ax1.set_title("(a) Blind Cumulative Recovery Funnel (Dev $N=1,650$; 15-Pointing 95% CI)")

    w_v1 = [cluster_boot_rate([r for r in dev_rows if r["width_inj_ms"] == ww], "clear_v1") for ww in widths]
    w_v2 = [cluster_boot_rate([r for r in dev_rows if r["width_inj_ms"] == ww], "clear_v2") for ww in widths]
    w_old = [cluster_boot_rate([r for r in dev_rows if r["width_inj_ms"] == ww], "pass_old_baseline") for ww in widths]

    ax2.errorbar(xw - 0.08, [z[0] for z in w_v1], yerr=[[z[0]-z[1] for z in w_v1], [z[2]-z[0] for z in w_v1]],
                 fmt="s--", capsize=4, lw=1.8, color="#4C72B0", label="Blind v1 (replot boxcar $\\leq 600$ ms)")
    ax2.errorbar(xw + 0.08, [z[0] for z in w_v2], yerr=[[z[0]-z[1] for z in w_v2], [z[2]-z[0] for z in w_v2]],
                 fmt="o-", capsize=4, lw=2.2, color="#DD8452", label="Blind v2 (SP RFI + blind $W_{50,\\mathrm{meas}} \\leq 600$ ms)")
    ax2.errorbar(xw, [z[0] for z in w_old], yerr=[[z[0]-z[1] for z in w_old], [z[2]-z[0] for z in w_old]],
                 fmt="^:", capsize=3, lw=1.6, color="#C44E52", label="Legacy Pipeline ($\\mathrm{DM}\\leq 1000$)")

    ax2.annotate(f"$W=500$ ms recovery:\n${w_v1[-1][0]:.2f}\\% \\to {w_v2[-1][0]:.2f}\\%$", xy=(4 + 0.08, w_v2[-1][0]), xytext=(2.80, 50.0),
                 arrowprops=dict(arrowstyle="->", color="#A84A1C", lw=1.3), fontsize=8.5, color="#A84A1C", fontweight="bold")
    ax2.set_xticks(xw); ax2.set_xticklabels(wlabs)
    ax2.set_xlabel("Injected Intrinsic Pulse Width $W_{\\mathrm{inj}}$")
    ax2.set_ylabel("Blind Final Recovery Rate (%)")
    ax2.set_ylim(-2, 74); ax2.legend(loc="upper right", frameon=True, framealpha=0.93)
    ax2.set_title("(b) Blind Final Recovery vs Injected Pulse Width (v1 vs v2 vs Legacy)")

    fig.tight_layout()
    save_fig(fig, "fig3a_stage_funnel_v1_v2")


    # ==============================================================================
    # 3. fig3b_morphology_completeness (Strictly BLIND Dev-1650)
    # ==============================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))
    morphs = [("gaussian", "Full-band Gaussian", "#4C72B0", "o-"),
              ("scattered", "Scattered Tail ($\\nu^{-4}$)", "#55A868", "s-"),
              ("partial_band", "Partial-band (50% BW)", "#C44E52", "D-"),
              ("adj_sidelobe", "Adj. 2-Beam Sidelobe", "#8172B3", "^-")]

    st_m = ["pass_tx", "pass_s2", "pass_s3b", "clear_v2"]
    st_ml = ["TX Det.", "Stage 2\nSubband", "Stage 3b\n20s RedN", "Stage 5-v2\nBlind Clear"]
    xm = np.arange(len(st_m)); wm = 0.19
    for k, (mkey, mname, col, _) in enumerate(morphs):
        sub = [r for r in dev_rows if r["morphology"] == mkey]
        vals, los, his = zip(*[cluster_boot_rate(sub, c) for c in st_m])
        ax1.bar(xm + (k - 1.5)*wm, vals, wm, yerr=[np.array(vals)-np.array(los), np.array(his)-np.array(vals)],
                capsize=2.5, color=col, alpha=0.90, label=f"{mname} ($N={len(sub)}$)")
        ax1.text(xm[-1] + (k - 1.5)*wm, vals[-1] + (his[-1]-vals[-1]) + 1.5, f"{vals[-1]:.1f}%",
                 ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col)

    ax1.set_xticks(xm); ax1.set_xticklabels(st_ml)
    ax1.set_ylabel("Blind Cumulative Recovery Rate (%)"); ax1.set_ylim(0, 122)
    ax1.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95)
    ax1.set_title("(a) Blind Survival Funnel Across Signal Morphologies (v2)")

    common_dms = {"500.0", "1500.0", "3000.0", "5000.0"}
    fbins = [(0, 12, "<12"), (12, 22, "12-22"), (22, 35, "22-35"), (35, 70, "35-65")]
    xf = np.arange(len(fbins))
    for mkey, mname, col, fmt in morphs:
        ys, ylo, yhi = [], [], []
        sub_m = [r for r in dev_rows if r["morphology"] == mkey and r["dm_inj"] in common_dms and float(r["snr_inj"]) >= 10.0]
        for f0, f1, _ in fbins:
            cell = [r for r in sub_m if f0 <= float(r["fluence_jy_ms"]) < f1]
            if len(cell) >= 5:
                p, lo, hi = cluster_boot_rate(cell, "clear_v2")
                ys.append(p); ylo.append(p - lo); yhi.append(hi - p)
            else:
                ys.append(np.nan); ylo.append(0); yhi.append(0)
        mask = ~np.isnan(np.array(ys))
        ax2.errorbar(xf[mask], np.array(ys)[mask], yerr=[np.array(ylo)[mask], np.array(yhi)[mask]],
                     fmt=fmt, capsize=4, lw=2.0, color=col, label=mname)

    ax2.set_xticks(xf); ax2.set_xticklabels([b[2] for b in fbins])
    ax2.set_xlabel("Band-Averaged Injected Fluence $\\mathcal{F}$ (Jy ms; $2^{1/4}$ unified)")
    ax2.set_ylabel("Blind Stage 5-v2 Clear Recovery (%)")
    ax2.set_ylim(-3, 108); ax2.legend(loc="center right", bbox_to_anchor=(0.98, 0.43), frameon=True, framealpha=0.95)
    ax2.set_title("(b) Fluence Response by Morphology (Blind, $\\mathrm{DM}\\ 500$--$5000$, S/N$\\geq$10)")

    fig.tight_layout()
    save_fig(fig, "fig3b_morphology_completeness")


    # ==============================================================================
    # 4. fig3c_strata_and_dm_extension (Blind Dev Strata + Held-Out + 20s Boundary)
    # ==============================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), gridspec_kw={"width_ratios": [1.55, 1.0]})
    dms = ["50.0", "200.0", "500.0", "1500.0", "3000.0", "5000.0", "7800.0"]
    xd = np.arange(len(dms))
    strata = [("LOW", "Dev LOW RFI (5 pointings)", "#55A868", "o-"),
              ("MEDIUM", "Dev MEDIUM RFI (5 pointings)", "#4C72B0", "s-"),
              ("HIGH", "Dev HIGH RFI/RedN (5 pointings)", "#C44E52", "^-")]

    for skey, sname, col, fmt in strata:
        sub_s = [r for r in dev_rows if r["stratum"] == skey and r["morphology"] == "gaussian"]
        ys, ylo, yhi = [], [], []
        for dm in dms:
            cell = [r for r in sub_s if r["dm_inj"] == dm]
            p, lo, hi = cluster_boot_rate(cell, "clear_v2")
            ys.append(p); ylo.append(p - lo); yhi.append(hi - p)
        ax1.errorbar(xd, ys, yerr=[ylo, yhi], fmt=fmt, capsize=3.5, lw=2.0, color=col, label=sname)

    # Overlay Held-Out 15 Gaussian overall curve on DM {200, 500, 1500, 3000, 5000}
    ho_dm_idx = [1, 2, 3, 4, 5]
    ho_ys, ho_lo, ho_hi = [], [], []
    for dm in [dms[i] for i in ho_dm_idx]:
        cell = [r for r in ho_rows if r["morphology"] == "gaussian" and r["dm_inj"] == dm]
        p, lo, hi = cluster_boot_rate(cell, "clear_v2")
        ho_ys.append(p); ho_lo.append(p - lo); ho_hi.append(hi - p)
    ax1.errorbar(ho_dm_idx, ho_ys, yerr=[ho_lo, ho_hi], fmt="D--", capsize=3.5, lw=2.0, color="#222222",
                 label="Held-Out 15 Untouched Mean (Gaussian)")

    ax1.axvline(4.5, color="0.4", ls="--", lw=1.2)
    ax1.text(4.62, 87, "Calibrated $\\mathrm{DM}>3000$\nextension (to $\\mathrm{DM}=7,800$)", fontsize=8.2, color="0.25")
    ax1.set_xticks(xd); ax1.set_xticklabels(["50", "200", "500", "1500", "3000", "5000", "7800"])
    ax1.set_xlabel("Injected $\\mathrm{DM}$ ($\\mathrm{pc\\,cm^{-3}}$)")
    ax1.set_ylabel("Blind Stage 5-v2 Clear Recovery (%)")
    ax1.set_ylim(-2, 106); ax1.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=7.6)
    ax1.set_title("(a) Blind Recovery by RFI Stratum Across $\\mathrm{DM}\\ 50$--$7800$ (v2)")

    in_seg = [r for r in dev_rows if r["dm_inj"] == "7800.0" and r["straddles_20s"] == "0"]
    cross_seg = [r for r in dev_rows if r["dm_inj"] == "7800.0" and r["straddles_20s"] == "1"]
    chk_cols = ["pass_tx", "pass_s2", "pass_s3b", "clear_v2"]
    chk_lbls = ["TX Det.", "Stage 2\nSubband", "Stage 3b\n20s RedN", "Stage 5-v2\nBlind Clear"]
    xc = np.arange(len(chk_cols)); wi = 0.34
    vi, loi, hii = zip(*[cluster_boot_rate(in_seg, c) for c in chk_cols])
    vc, loc, hic = zip(*[cluster_boot_rate(cross_seg, c) for c in chk_cols])
    ax2.bar(xc - wi/2, vi, wi, yerr=[np.array(vi)-np.array(loi), np.array(hii)-np.array(vi)], capsize=3,
            color="#4C72B0", alpha=0.88, label=f"Inside 20 s segment ($N={len(in_seg)}$)")
    ax2.bar(xc + wi/2, vc, wi, yerr=[np.array(vc)-np.array(loc), np.array(hic)-np.array(vc)], capsize=3,
            color="#55A868", alpha=0.90, label=f"Straddling $-l\\ 20$ boundary ($N={len(cross_seg)}$)")
    for i in range(len(xc)):
        ax2.text(xc[i] - wi/2, vi[i] + (hii[i]-vi[i]) + 1.5, f"{vi[i]:.1f}%", ha="center", va="bottom", fontsize=7.8)
        ax2.text(xc[i] + wi/2, vc[i] + (hic[i]-vc[i]) + 1.5, f"{vc[i]:.1f}%", ha="center", va="bottom", fontsize=7.8)
    ax2.text(0.5, 0.85, "No recovery drop observed in test sample\n(TransientX $-l\\ 20\\ \\mathrm{s}$ seglen, CLI $\\mathrm{overlap}=0\\ \\mathrm{s}$)",
             transform=ax2.transAxes, ha="center", va="center", fontsize=8.0,
             bbox=dict(boxstyle="round,pad=0.35", fc="#F5F8F2", ec="#55A868", alpha=0.92))
    ax2.set_xticks(xc); ax2.set_xticklabels(chk_lbls)
    ax2.set_ylabel("Blind $\\mathrm{DM}=7,800$ Recovery (%)"); ax2.set_ylim(0, 108)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.93)
    ax2.set_title("(b) Blind $\\mathrm{DM}=7,800$ Cross-Segment Boundary Test")

    fig.tight_layout()
    save_fig(fig, "fig3c_strata_and_dm_extension")


    # ==============================================================================
    # 5. fig4_rate_upper_limit (Blind v2 Rates + Inf-Retained Bootstrap CIs)
    # ==============================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1), gridspec_kw={"width_ratios": [1.45, 1.0]})
    merged = [r for r in rates_v4 if r["scope"] == "MERGED_DM_500_7800_UNIF"]
    w_styles = [
        ("50",  "#009E73", "o", "$W = 50$ ms ($q_0$ cap $\\sim 62$ Jy ms)"),
        ("100", "#D55E00", "s", "$W = 100$ ms (calibrated to 100 Jy ms)"),
        ("200", "#4C72B0", "^", "$W = 200$ ms (calibrated to 100 Jy ms)"),
        ("350", "#CC79A7", "D", "$W = 350$ ms (calibrated to 100 Jy ms)"),
        ("500", "#66A61E", "v", "$W = 500$ ms (calibrated to 100 Jy ms)"),
    ]

    for w_str, col, mk, lbl in w_styles:
        sub = sorted([r for r in merged if r["width_ms"] == w_str], key=lambda x: float(x["f0_jy_ms"]))
        f_cal = [float(r["f0_jy_ms"]) for r in sub if r["extrapolated"] == "0" and math.isfinite(float(r["r95_v2_sky_day"]))]
        y_cal = [float(r["r95_v2_sky_day"]) for r in sub if r["extrapolated"] == "0" and math.isfinite(float(r["r95_v2_sky_day"]))]
        f_ext = [float(r["f0_jy_ms"]) for r in sub if r["extrapolated"] == "1" and math.isfinite(float(r["r95_v2_sky_day"]))]
        y_ext = [float(r["r95_v2_sky_day"]) for r in sub if r["extrapolated"] == "1" and math.isfinite(float(r["r95_v2_sky_day"]))]
        if f_cal:
            ax1.plot(f_cal, y_cal, marker=mk, ms=6.2, lw=2.1, color=col, ls="-", label=lbl, zorder=4)
            if f_ext:
                ax1.plot([f_cal[-1]] + f_ext, [y_cal[-1]] + y_ext, marker=mk, ms=5.0, lw=1.5, color=col, ls="--", alpha=0.75, zorder=3)
        elif f_ext:
            ax1.plot(f_ext, y_ext, marker=mk, ms=5.0, lw=1.5, color=col, ls="--", alpha=0.75, zorder=3)

    ax1.errorbar([2.0], [1700], yerr=[[1700-900], [3200-1700]], fmt="s", ms=6.5, color="#222222", capsize=4, zorder=5,
                 label="Bhandari+2018 (narrow ms FRBs, $>2$ Jy ms)")
    ax1.errorbar([1.5], [7000], yerr=[[7000-4000], [12000-7000]], fmt="^", ms=6.5, color="#555555", capsize=4, zorder=5,
                 label="Champion+2016 (HTRU narrow ms FRBs)")
    ax1.axvline(100.0, color="0.45", ls=":", lw=1.1)
    ax1.text(115.0, 62000, "Dashed:\nextrapolated\n$>\\mathcal{F}_{\\max,\\mathrm{inj}}$\n\nConditional on\n1-bit model &\nGaussian eq-DM", va="top", fontsize=7.6, color="0.3")

    ax1.set_xscale("log"); ax1.set_yscale("log")
    ax1.set_xlim(1.1, 650); ax1.set_ylim(210, 9.5e4)
    ax1.set_xlabel("Specified On-Axis Fluence $\\mathcal{F}_0$ (Jy ms)")
    ax1.set_ylabel("Conditional 95% Rate Upper Limit $R_{95}$ ($\\mathrm{sky^{-1}\\,day^{-1}}$)")
    ax1.set_title("(a) Blind v2 Conditional 95% C.L. Upper Limits (DM 500–7800)")
    ax1.legend(loc="lower left", fontsize=7.4, frameon=True, framealpha=0.93)

    for w_str, col, mk, _ in w_styles:
        sub = sorted([r for r in merged if r["width_ms"] == w_str], key=lambda x: float(x["f0_jy_ms"]))
        fs = [float(r["f0_jy_ms"]) for r in sub]
        ovs = [float(r["overlap_corr_ratio"]) for r in sub]
        ax2.plot(fs, ovs, marker=mk, ms=5.5, lw=1.9, color=col, label=f"$W={w_str}$ ms")

    ax2.axhline(1.0, color="0.4", ls="--", lw=1.0)
    ov50_500 = float([r for r in merged if r["width_ms"]=="50" and float(r["f0_jy_ms"])==500.0][0]["overlap_corr_ratio"])
    ann_txt = ("Spacing $29.1' \\approx 2.02\\,\\theta_{\\mathrm{FWHM}}$:\noverlap $<0.1\\%$ for $\\mathcal{F}_0 \\leq 100$ Jy ms\n($W=50$ ms factor $= " + f"{ov50_500:.3f}" + "\\times$ at 500 Jy ms)")
    ax2.annotate(ann_txt, xy=(500, ov50_500), xytext=(12.5, 0.905),
                 arrowprops=dict(arrowstyle="->", color="#009E73", lw=1.2), fontsize=7.6,
                 bbox=dict(boxstyle="round,pad=0.3", fc="#F5F8F2", ec="#009E73", alpha=0.92))
    ax2.set_xscale("log"); ax2.set_xlim(8, 650); ax2.set_ylim(0.84, 1.02)
    ax2.set_xlabel("Specified On-Axis Fluence $\\mathcal{F}_0$ (Jy ms)")
    ax2.set_ylabel("13-Beam Overlap Factor $(\\Omega_{\\mathrm{eff,13b}}/13) / \\Omega_{\\mathrm{eff,1b}}$")
    ax2.set_title("(b) Adjacent-Beam Overlap Correction vs On-Axis Fluence")
    ax2.legend(loc="lower left", fontsize=7.8, frameon=True, framealpha=0.93)

    fig.tight_layout()
    save_fig(fig, "fig4_rate_upper_limit")
    print("ALL_V4_FIGURES_GENERATED_OK")


if __name__ == "__main__":
    main()
