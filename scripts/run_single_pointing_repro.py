#!/usr/bin/env python3
"""Self-contained single-pointing (13-beam) raw-data reproduction runner.

Runs the full end-to-end workflow from 13 raw PMPS filterbanks (<pointing>11..D1.fil):
  1. Verifies all 13 beam filterbanks exist under --data-root.
  2. Runs pinned TransientX Docker image on all 13 un-injected beams to obtain sibling events.
  3. Runs blind Stage 1-5 on the un-injected target beam (false-positive check).
  4. Injects 50 calibrated synthetic wide pulses (5W x 5DM x {Gaussian, Scattered})
     into two temporary .fil files using the exact Held-Out schedule, runs pinned
     TransientX + blind Stage 1-5 + replot_fil + continuous W50_meas.
  5. Evaluates both joint post-hoc truth matching and symmetric version-independent
     single-version matching (v1-only vs v2-only), cleaning temporary .fil files.
"""
import argparse
import csv
import json
import os
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np


def _find_target_beam_and_schedule(manifests_dir, pointing, target_beam_arg):
    ho_path = os.path.join(manifests_dir, "heldout_15_backgrounds.tsv")
    dev_path = os.path.join(manifests_dir, "stratified_15_backgrounds.tsv")
    ho_rows = list(csv.DictReader(open(ho_path, encoding="utf-8"), delimiter="\t")) if os.path.exists(ho_path) else []
    dev_rows = list(csv.DictReader(open(dev_path, encoding="utf-8"), delimiter="\t")) if os.path.exists(dev_path) else []

    target_beam = target_beam_arg.strip()
    stratum = "UNKNOWN"
    for r in ho_rows + dev_rows:
        if r["pointing"] == pointing:
            if not target_beam:
                target_beam = r["file"]
            stratum = r.get("stratum", "UNKNOWN")
            break
    if not target_beam:
        target_beam = f"{pointing}11"

    widths = [50.0, 100.0, 200.0, 350.0, 500.0]
    dms = [200.0, 500.0, 1500.0, 3000.0, 5000.0]
    rng = np.random.default_rng(20261208)
    pid = 20001
    matched_jobs = None
    for bi, b in enumerate(ho_rows):
        pt = b["pointing"]
        pt_jobs = []
        for fi in range(2):
            morph = "gaussian" if fi == 0 else "scattered"
            sn = f"ho_{bi:02d}_f{fi}"
            times = 65.0 + np.arange(25) * 76.0 + rng.uniform(-6.0, 6.0, size=25)
            pairs = [(w, dm) for w in widths for dm in dms]
            rng.shuffle(pairs)
            plist = []
            for k, (w, dm) in enumerate(pairs):
                snr_choice = [10.0, 14.0, 20.0][(bi + k) % 3]
                plist.append({
                    "pid": pid,
                    "suite": "heldout_750",
                    "morphology": morph,
                    "stratum": b["stratum"],
                    "pointing": pt,
                    "t_arr_s": round(float(times[k]), 2),
                    "straddles_20s": 0,
                    "dm_inj": dm,
                    "width_inj_ms": w,
                    "snr_inj": snr_choice,
                    "adj_gain": 1.0,
                })
                pid += 1
            pt_jobs.append((sn, fi, plist, 9500 + bi * 10 + fi))
        if pt == pointing:
            matched_jobs = pt_jobs

    if matched_jobs is None:
        rng2 = np.random.default_rng(20261211)
        matched_jobs = []
        pid2 = 90001
        for fi in range(2):
            morph = "gaussian" if fi == 0 else "scattered"
            sn = f"sp_{pointing}_f{fi}"
            times = 65.0 + np.arange(25) * 76.0 + rng2.uniform(-6.0, 6.0, size=25)
            pairs = [(w, dm) for w in widths for dm in dms]
            rng2.shuffle(pairs)
            plist = []
            for k, (w, dm) in enumerate(pairs):
                snr_choice = [10.0, 14.0, 20.0][k % 3]
                plist.append({
                    "pid": pid2,
                    "suite": "single_pointing_custom",
                    "morphology": morph,
                    "stratum": stratum,
                    "pointing": pointing,
                    "t_arr_s": round(float(times[k]), 2),
                    "straddles_20s": 0,
                    "dm_inj": dm,
                    "width_inj_ms": w,
                    "snr_inj": snr_choice,
                    "adj_gain": 1.0,
                })
                pid2 += 1
            matched_jobs.append((sn, fi, plist, 9900 + fi))

    return target_beam, stratum, matched_jobs


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Clean-environment 13-beam single-pointing reproduction runner")
    ap.add_argument("--pointing", default="PM0044_033", help="10-char PMPS pointing ID (default: PM0044_033)")
    ap.add_argument("--target-beam", default="", help="12-char target beam ID (default: auto from manifest or <pointing>11)")
    ap.add_argument("--data-root", default="", help="Directory containing the 13 .fil files (sets PMPS_DATA_ROOT)")
    ap.add_argument("--out-dir", default="", help="Output directory (sets REPRO_OUT_DIR)")
    ap.add_argument("--docker-image", default="", help="Override PULSARX_IMAGE (default: pinned SHA-256 digest)")
    ap.add_argument("--workers", type=int, default=4, help="Parallel Docker/processing workers (default: 4)")
    ap.add_argument("--keep-tmp", action="store_true", help="Keep temporary injected .fil files")
    args = ap.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    bundle_root = os.path.dirname(script_dir)
    exp_dir = os.path.join(bundle_root, "experiment_scripts")

    if args.data_root:
        os.environ["PMPS_DATA_ROOT"] = os.path.abspath(args.data_root)
    if args.out_dir:
        os.environ["REPRO_OUT_DIR"] = os.path.abspath(args.out_dir)
    if args.docker_image:
        os.environ["PULSARX_IMAGE"] = args.docker_image

    if exp_dir not in sys.path:
        sys.path.insert(0, exp_dir)

    import repro_config as cfg
    import run_step2_calibration as rs2
    import blind_eval_core as bec
    from verify_all_ffa_matches import beam_char, parse_fil_hdr

    out_dir = cfg.get_out_dir()
    tx_uninj_dir = os.path.join(out_dir, "tx_uninjected")
    tmp_inj_dir = os.path.join(out_dir, "tmp_inj")
    os.makedirs(tx_uninj_dir, exist_ok=True)

    target_beam, stratum, schedule_jobs = _find_target_beam_and_schedule(
        cfg.MANIFESTS_DIR, args.pointing, args.target_beam
    )

    print(f"[{time.strftime('%H:%M:%S')}] Single-Pointing Repro: pointing={args.pointing}, target_beam={target_beam} ({stratum})", flush=True)
    print(f"  data_root    = {cfg.get_data_root()}", flush=True)
    print(f"  out_dir      = {out_dir}", flush=True)
    print(f"  docker_image = {cfg.get_docker_image()}", flush=True)
    print(f"  docker_user  = {cfg.get_docker_user()}", flush=True)

    # 1. Verify all 13 beam filterbanks exist
    beam_fils = {}
    for b in range(1, 14):
        bn = f"{args.pointing}{beam_char(b)}1"
        bp = cfg.resolve_fil_path(bn)
        if not os.path.exists(bp):
            raise FileNotFoundError(f"Missing beam {b}/13 filterbank: expected {bp}")
        beam_fils[bn] = os.path.realpath(bp)
    print(f"  Verified all 13 beam .fil files for {args.pointing}.", flush=True)

    # 2. Load ATNF catalog & beam coordinates (manifest + SIGPROC header fallback)
    atnf_list = rs2.load_atnf_list()
    coords = cfg.load_beam_coords()
    for bn, bp in beam_fils.items():
        if bn not in coords:
            coords[bn] = cfg.coords_from_fil_header(parse_fil_hdr(bp))
    print(f"  ATNF catalog loaded ({len(atnf_list)} entries); target coords (l,b)=({coords[target_beam][0]:.3f}, {coords[target_beam][1]:.3f})", flush=True)

    # 3. Run pinned TransientX Docker on all 13 un-injected beams
    tx_uninj_tasks = [(tx_uninj_dir, bn, beam_fils[bn]) for bn in sorted(beam_fils)]
    print(f"[{time.strftime('%H:%M:%S')}] Running TransientX (pinned image) on all 13 un-injected beams (workers={args.workers})...", flush=True)
    with ThreadPoolExecutor(max_workers=max(1, min(args.workers, 13))) as ex:
        tx_res = list(ex.map(rs2.run_tx_docker, tx_uninj_tasks))
    failed_tx = [r for r in tx_res if r[1] != 0]
    if failed_tx:
        raise RuntimeError(f"TransientX failed on un-injected beams: {failed_tx}")
    os.environ["PMPS_CANDS_ROOT"] = tx_uninj_dir

    # Build sibling event cache from freshly generated 13-beam .cands
    sib_cache = bec.get_sibling_events_for_bg(target_beam, cands_roots=[tx_uninj_dir])

    # 4. Run blind Stage 1-5 on the un-injected target beam (false-positive check)
    target_fil = beam_fils[target_beam]
    n_raw_bg, bg_evs = bec.run_blind_stage1_to_stage4(
        target_fil, target_beam, tx_uninj_dir, target_beam, sib_cache, atnf_list, coords, partner_events=None
    )
    bec.run_blind_replot_for_file(tx_uninj_dir, target_beam, target_fil, bg_evs)
    bec.finalize_stage5_blind_w50(target_fil, bg_evs)
    uninj_funnel = {
        "raw_cands": n_raw_bg,
        "events": len(bg_evs),
        "s1": sum(e["pass_s1"] for e in bg_evs),
        "s2": sum(e["pass_s2"] for e in bg_evs),
        "s3": sum(e["pass_s3"] for e in bg_evs),
        "s3b": sum(e["pass_s3b"] for e in bg_evs),
        "s4_v1": sum(e["pass_s4_v1"] for e in bg_evs),
        "s4_v2": sum(e["pass_s4_v2"] for e in bg_evs),
        "s5_v1": sum(e["pass_s5_v1"] for e in bg_evs),
        "s5_v2": sum(e["pass_s5_v2"] for e in bg_evs),
    }
    print(f"  Un-injected {target_beam} funnel: {uninj_funnel}", flush=True)

    # 5. Inject 50 held-out synthetic wide pulses across 2 temporary .fil files and run blind pipeline
    shutil.rmtree(tmp_inj_dir, ignore_errors=True)
    os.makedirs(tmp_inj_dir, exist_ok=True)
    try:
        inj_pulses_by_sim = {}
        tx_inj_tasks = []
        for sn, fi, plist, seed in schedule_jobs:
            print(f"[{time.strftime('%H:%M:%S')}] Injecting 25 {plist[0]['morphology']} pulses into {sn}.fil (seed={seed})...", flush=True)
            injected = rs2.inject_one_fil((tmp_inj_dir, sn, target_beam, target_fil, plist, seed))
            inj_pulses_by_sim[sn] = injected
            tx_inj_tasks.append((tmp_inj_dir, sn, os.path.join(tmp_inj_dir, f"{sn}.fil")))

        print(f"[{time.strftime('%H:%M:%S')}] Running TransientX (pinned image) on {len(tx_inj_tasks)} injected .fil files...", flush=True)
        with ThreadPoolExecutor(max_workers=max(1, min(args.workers, len(tx_inj_tasks)))) as ex:
            inj_tx_res = list(ex.map(rs2.run_tx_docker, tx_inj_tasks))
        failed_inj_tx = [r for r in inj_tx_res if r[1] != 0]
        if failed_inj_tx:
            raise RuntimeError(f"TransientX failed on injected files: {failed_inj_tx}")

        final_rows = []
        joint_v1, joint_v2, fair_v1, fair_v2 = {}, {}, {}, {}
        ambig_all, ambig_v1, ambig_v2 = 0, 0, 0

        for sn, fi, _, _ in schedule_jobs:
            sim_fil = os.path.join(tmp_inj_dir, f"{sn}.fil")
            pulses = inj_pulses_by_sim[sn]
            _, evs = bec.run_blind_stage1_to_stage4(
                sim_fil, target_beam, tmp_inj_dir, sn, sib_cache, atnf_list, coords, partner_events=None
            )
            bec.run_blind_replot_for_file(tmp_inj_dir, sn, sim_fil, evs)
            bec.finalize_stage5_blind_w50(sim_fil, evs)

            jrows = bec.strict_posthoc_truth_match(pulses, evs, untouched_bg_events=bg_evs)
            final_rows.extend(jrows)
            for r in jrows:
                joint_v1[int(r["pid"])] = int(r["clear_v1"])
                joint_v2[int(r["pid"])] = int(r["clear_v2"])

            m1, st1 = bec.match_single_version_fair(pulses, evs, "pass_s5_v1", untouched_bg_events=bg_evs)
            m2, st2 = bec.match_single_version_fair(pulses, evs, "pass_s5_v2", untouched_bg_events=bg_evs)
            fair_v1.update({int(k): v for k, v in m1.items()})
            fair_v2.update({int(k): v for k, v in m2.items()})
            ambig_all += st1["ambig_all_tol"]
            ambig_v1 += st1["ambig_surv_tol"]
            ambig_v2 += st2["ambig_surv_tol"]
    finally:
        if not args.keep_tmp:
            shutil.rmtree(tmp_inj_dir, ignore_errors=True)

    final_rows.sort(key=lambda r: int(r["pid"]))
    out_tsv = os.path.join(out_dir, "single_pointing_per_pulse.tsv")
    fns = list(dict.fromkeys(k for r in final_rows for k in r.keys()))
    with open(out_tsv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fns, delimiter="\t", restval="")
        w.writeheader()
        w.writerows(final_rows)

    all_pids = sorted(joint_v1.keys())
    diff_v1 = sum(1 for k in all_pids if joint_v1[k] != fair_v1[k])
    diff_v2 = sum(1 for k in all_pids if joint_v2[k] != fair_v2[k])

    by_width = {}
    for wv in (50.0, 100.0, 200.0, 350.0, 500.0):
        sub = [r for r in final_rows if float(r["width_inj_ms"]) == wv]
        by_width[f"{int(wv)}ms"] = {
            "n": len(sub),
            "clear_v1": sum(int(r["clear_v1"]) for r in sub),
            "clear_v2": sum(int(r["clear_v2"]) for r in sub),
        }

    rescue_counts = dict(Counter(r["rescued_by"] for r in final_rows if int(r["clear_v2"]) == 1))

    # Optional comparison against archived heldout_750 per-pulse rows
    archived_cmp = None
    arch_path = os.path.join(cfg.RESULTS_DIR, "blind_heldout_750_per_pulse.tsv")
    if os.path.exists(arch_path):
        arch_rows = [r for r in csv.DictReader(open(arch_path, encoding="utf-8"), delimiter="\t") if r["pointing"] == args.pointing]
        if arch_rows:
            arch_rows.sort(key=lambda r: int(r["pid"]))
            arch_v1 = {int(r["pid"]): int(r["clear_v1"]) for r in arch_rows}
            arch_v2 = {int(r["pid"]): int(r["clear_v2"]) for r in arch_rows}
            archived_cmp = {
                "n_archived": len(arch_rows),
                "archived_v1": sum(arch_v1.values()),
                "archived_v2": sum(arch_v2.values()),
                "v1_exact_pulse_matches": sum(1 for k in all_pids if joint_v1[k] == arch_v1.get(k)),
                "v2_exact_pulse_matches": sum(1 for k in all_pids if joint_v2[k] == arch_v2.get(k)),
            }

    summary = {
        "pointing": args.pointing,
        "target_beam": target_beam,
        "stratum": stratum,
        "docker_image": cfg.get_docker_image(),
        "elapsed_s": round(time.time() - t0, 1),
        "uninjected_target_funnel": uninj_funnel,
        "n_injected": len(final_rows),
        "joint_v1": sum(joint_v1.values()),
        "joint_v2": sum(joint_v2.values()),
        "net_gain": sum(joint_v2.values()) - sum(joint_v1.values()),
        "fair_v1": sum(fair_v1.values()),
        "fair_v2": sum(fair_v2.values()),
        "fair_diff_v1": diff_v1,
        "fair_diff_v2": diff_v2,
        "ambig_all_ev_in_tol": ambig_all,
        "ambig_v1_final_in_tol": ambig_v1,
        "ambig_v2_final_in_tol": ambig_v2,
        "rescue_counts": rescue_counts,
        "by_width": by_width,
        "archived_heldout_comparison": archived_cmp,
    }
    out_json = os.path.join(out_dir, "single_pointing_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== Single-Pointing Verification COMPLETE in {summary['elapsed_s']}s ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
