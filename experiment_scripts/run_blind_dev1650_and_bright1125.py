#!/usr/bin/env python3
"""Phase 1: Run zero-truth-leakage blind Stage 1-5 evaluation on Dev 1,650 + Bright 1,125 + 15 untouched Dev backgrounds."""
import csv, glob, json, math, os, shutil, sys, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from multiprocessing import Pool
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
import repro_config as cfg
import pipeline
import run_step2_calibration as rs2
import step3_bright_end_inject as sb3
import blind_eval_core as bec
from verify_all_ffa_matches import OUT_DIR, BASE, parse_fil_hdr

CAL_DIR = cfg.get_cal_dir()
FULL_DIR = os.path.join(CAL_DIR, 'full')
BLIND_DIR = cfg.get_blind_dir()
TMP_DEV = os.path.join(BLIND_DIR, 'tmp_dev')
TMP_BR = os.path.join(BLIND_DIR, 'tmp_br')


def _worker_s1_to_s4(arg):
    sim_dir, sim_name, bg_file, fil_path, sib_cache, atnf_list, coords, partner_evs = arg
    n_raw, evs = bec.run_blind_stage1_to_stage4(
        fil_path, bg_file, sim_dir, sim_name, sib_cache, atnf_list, coords, partner_events=partner_evs
    )
    return sim_name, n_raw, evs


def _worker_replot(arg):
    sim_dir, sim_name, fil_path, evs = arg
    bec.run_blind_replot_for_file(sim_dir, sim_name, fil_path, evs)
    bec.finalize_stage5_blind_w50(fil_path, evs)
    return sim_name, evs


def run_dev_1650():
    t0 = time.time()
    os.makedirs(BLIND_DIR, exist_ok=True)
    print(f'[{time.strftime("%H:%M:%S")}] === PHASE 1A: Blind Dev 1,650 + 15 Untouched Backgrounds ===', flush=True)
    bg_rows = list(csv.DictReader(open(os.path.join(cfg.MANIFESTS_DIR, 'stratified_15_backgrounds.tsv')), delimiter='\t'))
    sib_cache = json.load(open(os.path.join(CAL_DIR, 'bg15_sibling_events.json')))
    atnf_list = rs2.load_atnf_list()
    coords = cfg.load_beam_coords()

    shutil.rmtree(TMP_DEV, ignore_errors=True)
    os.makedirs(TMP_DEV, exist_ok=True)

    # 1. Evaluate 15 untouched un-injected Dev backgrounds through exact blind Stage 1-5
    bg_jobs = []
    need_tx = []
    for i, b in enumerate(bg_rows):
        fn = b['file']
        src_fil = cfg.resolve_fil_path(fn)
        sn = f'ubg_{i:02d}'
        dst_fil = os.path.join(TMP_DEV, f'{sn}.fil')
        os.symlink(src_fil, dst_fil)
        existing_c = glob.glob(os.path.join(cfg.get_cands_root(), f'{fn}_*.cands'))
        if existing_c:
            shutil.copy2(existing_c[0], os.path.join(TMP_DEV, f'tx_{sn}_orig.cands'))
        else:
            need_tx.append((TMP_DEV, sn))
        bg_jobs.append((sn, fn, dst_fil))
    if need_tx:
        print(f'  Running TX Docker on {len(need_tx)} untouched Dev backgrounds...', flush=True)
        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(rs2.run_tx_docker, need_tx))

    with Pool(12) as pool:
        bg_s4 = pool.map(_worker_s1_to_s4, [(TMP_DEV, sn, fn, dst_fil, sib_cache, atnf_list, coords, None) for sn, fn, dst_fil in bg_jobs])
    rep_bg_args = [(TMP_DEV, sn, os.path.join(TMP_DEV, f'{sn}.fil'), evs) for sn, _, evs in bg_s4]
    with ThreadPoolExecutor(max_workers=6) as ex:
        bg_final = list(ex.map(_worker_replot, rep_bg_args))

    bg_ev_by_file = {}
    dev_bg_fp_summary = {'n_backgrounds': len(bg_rows), 'raw_cands': 0, 'events': 0, 's1': 0, 's2': 0, 's3': 0, 's3b': 0, 's4_v1': 0, 's4_v2': 0, 's5_v1': 0, 's5_v2': 0, 'old_baseline': 0}
    for (sn, n_raw, _), (_, evs) in zip(bg_s4, bg_final):
        fn = next(x[1] for x in bg_jobs if x[0] == sn)
        bg_ev_by_file[fn] = evs
        dev_bg_fp_summary['raw_cands'] += n_raw
        dev_bg_fp_summary['events'] += len(evs)
        for k in ('s1','s2','s3','s3b','s4_v1','s4_v2','s5_v1','s5_v2'):
            dev_bg_fp_summary[k] += sum(e[f'pass_{k}'] for e in evs)
        dev_bg_fp_summary['old_baseline'] += sum(e['pass_old'] for e in evs)
    json.dump(dev_bg_fp_summary, open(f'{BLIND_DIR}/dev_bg15_blind_fp.json', 'w'), indent=2)
    print('  Untouched Dev-15 FP summary:', dev_bg_fp_summary, flush=True)

    # Save untouched Dev-15 events so unified proxy script can also reuse them without re-running TX
    bg_ev_save = {}
    for fn, evs in bg_ev_by_file.items():
        bg_ev_save[fn] = [{k: v for k, v in e.items() if k != 'raw_line'} for e in evs]
    json.dump(bg_ev_save, open(f'{BLIND_DIR}/dev_bg15_events.json', 'w'))

    # 2. Regenerate all 68 simulated .fil files in TMP_DEV + symlink FULL_DIR/tx_*.cands
    sim_jobs = rs2.build_schedule('full', bg_rows)
    inj_tasks = [(TMP_DEV, j[0], j[1], j[2], j[3], j[4]) for j in sim_jobs]
    print(f'  Regenerating {len(inj_tasks)} sim .fil files...', flush=True)
    with Pool(8) as pool:
        inj_res = pool.map(rs2.inject_one_fil, inj_tasks, chunksize=1)
    all_inj = [x for sub in inj_res for x in sub]
    by_sim = defaultdict(list)
    for x in all_inj:
        by_sim[x['sim_file']].append(x)

    for j in sim_jobs:
        sn = j[0]
        cfs = glob.glob(f'{FULL_DIR}/tx_{sn}*.cands')
        assert cfs, f'Missing .cands for {sn}'
        for cf in cfs:
            dst = os.path.join(TMP_DEV, os.path.basename(cf))
            if not os.path.exists(dst):
                os.symlink(cf, dst)

    # Collect partner events (adjs_00..05) keyed by bg_file
    partner_ev_map = {}
    for j in sim_jobs:
        sn, bg_fn = j[0], j[1]
        if sn.startswith('adjs_') or 'partner' in sn:
            _, pevs = bec.parse_raw_and_cluster_blind(TMP_DEV, sn)
            partner_ev_map[bg_fn] = pevs

    eval_args = []
    for j in sim_jobs:
        sn, bg_file, _, plist, _ = j
        if sn.startswith('adjs_') or 'partner' in plist[0]['suite']:
            continue
        p_evs_dict = None
        if plist[0].get('adj_beam_file') and plist[0]['adj_beam_file'] in partner_ev_map:
            afn = plist[0]['adj_beam_file']
            p_evs_dict = {afn: partner_ev_map[afn]}
        eval_args.append((TMP_DEV, sn, bg_file, os.path.join(TMP_DEV, f'{sn}.fil'), sib_cache, atnf_list, coords, p_evs_dict))

    print(f'  Running blind Stage 1-4 on {len(eval_args)} primary/adj sim files...', flush=True)
    with Pool(12) as pool:
        s4_outs = pool.map(_worker_s1_to_s4, eval_args)

    rep_args = [(TMP_DEV, sn, os.path.join(TMP_DEV, f'{sn}.fil'), evs) for sn, _, evs in s4_outs]
    print(f'  Running blind Stage 5 (replot_fil + blind W50) across {len(rep_args)} files...', flush=True)
    with ThreadPoolExecutor(max_workers=6) as ex:
        s5_outs = list(ex.map(_worker_replot, rep_args))
    evs_by_sim = {sn: evs for sn, evs in s5_outs}

    # Save ALL blind surviving events before deleting TMP_DEV (reproducibility!)
    shutil.rmtree(TMP_DEV, ignore_errors=True)
    print(f'  Cleaned up {TMP_DEV}. Matching post-hoc against 1,650 truth...', flush=True)

    final_rows = []
    bg_by_sim = {j[0]: j[1] for j in sim_jobs}
    for sn, evs in evs_by_sim.items():
        pulses = by_sim[sn]
        bg_fn = bg_by_sim[sn]
        matched = bec.strict_posthoc_truth_match(pulses, evs, untouched_bg_events=bg_ev_by_file.get(bg_fn, []))
        final_rows.extend(matched)

    final_rows.sort(key=lambda r: int(r['pid']))
    out_dev = f'{BLIND_DIR}/blind_dev_1650_per_pulse.tsv'
    with open(out_dev, 'w', newline='') as f:
        fns = list(dict.fromkeys(k for r in final_rows for k in r.keys()))
        w = csv.DictWriter(f, fieldnames=fns, delimiter='\t', restval='')
        w.writeheader(); w.writerows(final_rows)

    print(f'  Saved {len(final_rows)} blind Dev rows in {time.time()-t0:.1f}s!', flush=True)
    for k in ('pass_tx','pass_s1','pass_s2','pass_s3','pass_s3b','pass_s4_v1','pass_s4_v2','pass_s5_v1','pass_s5_v2','clear_v1','clear_v2','pass_old_baseline'):
        c = sum(int(r[k]) for r in final_rows)
        print(f'    {k:18s}: {c:4d} / {len(final_rows)} ({100*c/len(final_rows):.2f}%)', flush=True)
    print('  By width (blind clear_v1 -> clear_v2 | total s5_v1 -> s5_v2):')
    for wv in [50.0, 100.0, 200.0, 350.0, 500.0]:
        sub = [r for r in final_rows if float(r['width_inj_ms']) == wv]
        cv1 = sum(r['clear_v1'] for r in sub); cv2 = sum(r['clear_v2'] for r in sub)
        pv1 = sum(r['pass_s5_v1'] for r in sub); pv2 = sum(r['pass_s5_v2'] for r in sub)
        print(f'    W={wv:5.1f}ms: clear {cv1}/{len(sub)} ({100*cv1/len(sub):.2f}%) -> {cv2}/{len(sub)} ({100*cv2/len(sub):.2f}%) | total {pv1} -> {pv2}', flush=True)
    # Check if there is any difference >250ms in t_det_s vs t_arr_s and rescue attribution
    from collections import Counter
    print('  Rescue attribution (blind):', Counter(r['rescued_by'] for r in final_rows if r['clear_v2'] == 1), flush=True)
    return bg_ev_by_file


def run_bright_1125(bg_ev_by_file):
    t0 = time.time()
    print(f'\n[{time.strftime("%H:%M:%S")}] === PHASE 1B: Blind Dev Bright-End 1,125 ===', flush=True)
    bg_rows = list(csv.DictReader(open(os.path.join(cfg.MANIFESTS_DIR, 'stratified_15_backgrounds.tsv')), delimiter='\t'))
    sib_cache = json.load(open(os.path.join(CAL_DIR, 'bg15_sibling_events.json')))
    atnf_list = rs2.load_atnf_list()
    coords = cfg.load_beam_coords()

    shutil.rmtree(TMP_BR, ignore_errors=True)
    os.makedirs(TMP_BR, exist_ok=True)
    sim_jobs = sb3.build_bright_schedule(bg_rows)
    inj_tasks = [(TMP_BR, j[0], j[1], j[2], j[3], j[4]) for j in sim_jobs]
    with Pool(8) as pool:
        inj_res = pool.map(rs2.inject_one_fil, inj_tasks, chunksize=1)
    all_inj = [x for sub in inj_res for x in sub]
    by_sim = defaultdict(list)
    for x in all_inj:
        by_sim[x['sim_file']].append(x)

    tx_tasks = [(TMP_BR, j[0]) for j in sim_jobs]
    print(f'  Running TX Docker on {len(tx_tasks)} bright-end .fil files...', flush=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(rs2.run_tx_docker, t) for t in tx_tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            sn, rc, dt = fut.result()
            if i % 15 == 0 or i == len(tx_tasks):
                print(f'    TX [{i}/{len(tx_tasks)}]', flush=True)

    eval_args = [(TMP_BR, j[0], j[1], os.path.join(TMP_BR, f'{j[0]}.fil'), sib_cache, atnf_list, coords, None) for j in sim_jobs]
    with Pool(12) as pool:
        s4_outs = pool.map(_worker_s1_to_s4, eval_args)
    rep_args = [(TMP_BR, sn, os.path.join(TMP_BR, f'{sn}.fil'), evs) for sn, _, evs in s4_outs]
    with ThreadPoolExecutor(max_workers=6) as ex:
        s5_outs = list(ex.map(_worker_replot, rep_args))
    evs_by_sim = {sn: evs for sn, evs in s5_outs}

    shutil.rmtree(TMP_BR, ignore_errors=True)
    print(f'  Cleaned up {TMP_BR}. Matching post-hoc against 1,125 truth...', flush=True)

    final_rows = []
    bg_by_sim = {j[0]: j[1] for j in sim_jobs}
    for sn, evs in evs_by_sim.items():
        matched = bec.strict_posthoc_truth_match(by_sim[sn], evs, untouched_bg_events=bg_ev_by_file.get(bg_by_sim[sn], []))
        final_rows.extend(matched)

    final_rows.sort(key=lambda r: int(r['pid']))
    out_br = f'{BLIND_DIR}/blind_bright_1125_per_pulse.tsv'
    with open(out_br, 'w', newline='') as f:
        fns = list(dict.fromkeys(k for r in final_rows for k in r.keys()))
        w = csv.DictWriter(f, fieldnames=fns, delimiter='\t', restval='')
        w.writeheader(); w.writerows(final_rows)

    print(f'  Saved {len(final_rows)} blind Bright-End rows in {time.time()-t0:.1f}s!', flush=True)
    for wv in [50.0, 100.0, 200.0, 350.0, 500.0]:
        sub = [r for r in final_rows if float(r['width_inj_ms']) == wv]
        cv1 = sum(r['clear_v1'] for r in sub); cv2 = sum(r['clear_v2'] for r in sub)
        print(f'    W={wv:5.1f}ms: clear_v1={cv1}/{len(sub)} ({100*cv1/len(sub):.1f}%) -> clear_v2={cv2}/{len(sub)} ({100*cv2/len(sub):.1f}%)', flush=True)


if __name__ == '__main__':
    bg_ev_by_file = run_dev_1650()
    run_bright_1125(bg_ev_by_file)
