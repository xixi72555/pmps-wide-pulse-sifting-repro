#!/usr/bin/env python3
"""Standalone Python 3 stdlib script to reproduce and verify every headline table and assertion
from the archived blind-validation, event-level audit, and conditional-rate results."""
import csv
import json
import os
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
MAN = os.path.join(ROOT, "manifests")


def read_tsv(name):
    with open(os.path.join(RES, name), newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def read_json(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


def main():
    dev = read_tsv("blind_dev_1650_per_pulse.tsv")
    br = read_tsv("blind_bright_1125_per_pulse.tsv")
    ho = read_tsv("blind_heldout_750_per_pulse.tsv")
    dev_fp = read_json("dev_bg15_blind_fp.json")
    ho_fp = read_json("heldout_bg15_blind_fp.json")
    leg = read_tsv("baseline_legacy_vs_blind_v4.tsv")
    prx = read_tsv("baseline_unified_proxy_v4.tsv")
    ul = read_tsv("rate_upper_limits_v4_blind.tsv")
    aud = read_tsv("event_level_known_audit.tsv")
    aud_sum = read_json("event_level_known_audit_summary.json")
    fair = read_json("fair_matching_audit.json")
    disp = read_tsv("key_candidates_disposition.tsv")

    # Verify disjointness between Dev-15 and Held-Out-15 pointings
    with open(os.path.join(MAN, "stratified_15_backgrounds.tsv")) as f:
        dev_pts = {r["pointing"] for r in csv.DictReader(f, delimiter="\t")}
    with open(os.path.join(MAN, "heldout_15_backgrounds.tsv")) as f:
        ho_pts = {r["pointing"] for r in csv.DictReader(f, delimiter="\t")}
    assert len(dev_pts) == 15 and len(ho_pts) == 15 and dev_pts.isdisjoint(ho_pts), "Pointing overlap detected!"

    # 1. Headline Dev-1650 Blind Recovery & Rescue Attribution
    d_old = sum(int(r["pass_old_baseline"]) for r in dev)
    d_v1 = sum(int(r["clear_v1"]) for r in dev)
    d_v2 = sum(int(r["clear_v2"]) for r in dev)
    d_resc = Counter(r["rescued_by"] for r in dev if r["clear_v2"] == "1")
    assert len(dev) == 1650 and d_old == 77 and d_v1 == 442 and d_v2 == 778
    assert d_resc == Counter({"NONE": 442, "S4_ONLY": 239, "S5_ONLY": 66, "BOTH_S4_S5": 31})

    print("=== 1. BLIND DEVELOPMENT SUITE (N=1,650) ===")
    print(f"Legacy={d_old}/1650 ({100*d_old/1650:.2f}%), Blind v1={d_v1}/1650 ({100*d_v1/1650:.2f}%), Blind v2={d_v2}/1650 ({100*d_v2/1650:.2f}%), v2/Legacy={d_v2/d_old:.2f}x")
    print("Rescue breakdown:", dict(d_resc))
    for w in ("50.0", "100.0", "200.0", "350.0", "500.0"):
        sub = [r for r in dev if r["width_inj_ms"] == w]
        c1 = sum(int(r["clear_v1"]) for r in sub); c2 = sum(int(r["clear_v2"]) for r in sub)
        print(f"  W={w:>5s} ms: v1={c1}/{len(sub)} ({100*c1/len(sub):.2f}%) -> v2={c2}/{len(sub)} ({100*c2/len(sub):.2f}%)")

    # 2. Bright-End 1,125
    assert len(br) == 1125
    print("\n=== 2. BLIND BRIGHT-END SUITE (N=1,125) ===")
    for w in ("50.0", "100.0", "200.0", "350.0", "500.0"):
        sub = [r for r in br if r["width_inj_ms"] == w]
        c1 = sum(int(r["clear_v1"]) for r in sub); c2 = sum(int(r["clear_v2"]) for r in sub)
        print(f"  W={w:>5s} ms: v1={c1}/{len(sub)} ({100*c1/len(sub):.1f}%) -> v2={c2}/{len(sub)} ({100*c2/len(sub):.1f}%)")

    # 3. Held-Out 750 + Untouched Background FPs
    h_v1 = sum(int(r["clear_v1"]) for r in ho)
    h_v2 = sum(int(r["clear_v2"]) for r in ho)
    h_resc = Counter(r["rescued_by"] for r in ho if r["clear_v2"] == "1")
    assert len(ho) == 750 and h_v1 == 157 and h_v2 == 358
    assert dev_fp["s5_v2"] == 0 and ho_fp["s5_v2"] == 0
    print("\n=== 3. BLIND UNTOUCHED HELD-OUT SUITE (15 Disjoint Pointings, N=750) ===")
    print(f"Blind v1={h_v1}/750 ({100*h_v1/750:.2f}%) -> Blind v2={h_v2}/750 ({100*h_v2/750:.2f}%), Rescue={dict(h_resc)}")
    print(f"Untouched FPs: Dev-15={dev_fp['s5_v2']}/15 (from {dev_fp['events']} events), HeldOut-15={ho_fp['s5_v2']}/15 (from {ho_fp['events']} events)")

    # 4. Unified Proxy
    print("\n=== 4. UNIFIED SINGLE-BEAM PROXY VS BLIND v1/v2 ===")
    for r in prx:
        print(f"  {r['domain']}: Proxy SN>=8={r['uproxy_sn8_pct']}%, SN>=7={r['uproxy_sn7_pct']}% | v1={r['blind_v1_pct']}% | v2={r['blind_v2_pct']}% | FP Dev15={r['dev15_fp_uproxy_sn8']}/{r['dev15_fp_uproxy_sn7']} HeldOut15={r['ho15_fp_uproxy_sn8']}/{r['ho15_fp_uproxy_sn7']}")

    # 5. Event-Level Audit & Key Candidates
    assert len(aud) == 4478 + 346
    assert aud_sum["Stage3b_4478"]["total"] == 4478 and aud_sum["Stage4_346"]["total"] == 346
    assert len(disp) == 6
    print("\n=== 5. EVENT-LEVEL KNOWN-SOURCE AUDIT & KEY CANDIDATES ===")
    print("Stage 3b (4,478):", aud_sum["Stage3b_4478"]["verdict_counts"])
    print("Stage 4  (346):  ", aud_sum["Stage4_346"]["verdict_counts"])
    print("Peryton W50_meas:", aud_sum["peryton"])

    # 6. Conditional Rate Limits at F0=50 Jy ms (MERGED Gaussian)
    print("\n=== 6. CONDITIONAL 95% RATE LIMITS (MERGED DM 500-7800 @ F0=50 Jy ms) ===")
    for r in ul:
        if r["scope"] == "MERGED_DM_500_7800_UNIF" and float(r["f0_jy_ms"]) == 50.0:
            print(f"  W={r['width_ms']:>3s} ms: R95_v2={r['r95_v2_sky_day']} {r['r95_v2_ci95']} (zero_boot={r['boot_zero_exp_frac']}) | R95_v1={r['r95_v1_sky_day']} [{r['cal_status']}]")

    # 7. Symmetric Fair-Matching & 15/15 Per-Pointing Held-Out Gain Check
    assert fair["dev_1650"]["diff_v1"] == 0 and fair["dev_1650"]["diff_v2"] == 0 and fair["dev_1650"]["ambig_all_ev_in_tol"] == 0
    assert fair["heldout_750"]["diff_v1"] == 0 and fair["heldout_750"]["diff_v2"] == 0 and fair["heldout_750"]["ambig_all_ev_in_tol"] == 0
    assert fair["all_15_pointings_net_positive"] is True
    assert all(v["net_gain"] > 0 for v in fair["heldout_per_pointing"].values())
    print("\n=== 7. SYMMETRIC VERSION-INDEPENDENT MATCHING & 15/15 HELD-OUT GAIN ===")
    print("  Dev-1,650 fair match:", fair["dev_1650"])
    print("  Held-Out-750 fair match:", fair["heldout_750"])
    print("  All 15/15 held-out pointings strictly positive net gain:", fair["all_15_pointings_net_positive"])

    print("\nALL REPRODUCTION CHECKS PASSED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
