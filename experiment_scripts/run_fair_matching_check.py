#!/usr/bin/env python3
"""Verify symmetric version-independent per-version post-hoc matching on Dev-1,650 and Held-Out-750."""
import csv, glob, json, os, shutil, sys, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
import repro_config as cfg
import run_step2_calibration as rs2
import blind_eval_core as bec
from verify_all_ffa_matches import OUT_DIR, BASE

CAL_DIR = cfg.get_cal_dir()
FULL_DIR = os.path.join(CAL_DIR, 'full')
BLIND_DIR = cfg.get_blind_dir()


def _w_s1_4(arg):
    sim_dir, sn, bg_file, fil_p, sib_cache, atnf_list, coords, partner_evs = arg
    n_raw, evs = bec.run_blind_stage1_to_stage4(fil_p, bg_file, sim_dir, sn, sib_cache, atnf_list, coords, partner_events=partner_evs)
    return sn, n_raw, evs


def _w_s5(arg):
    sim_dir, sn, fil_p, evs = arg
    bec.run_blind_replot_for_file(sim_dir, sn, fil_p, evs)
    bec.finalize_stage5_blind_w50(fil_p, evs)
    return sn, evs


def eval_suite(name, sim_jobs, by_sim, bg_ev_by_file, sib_cache, atnf_list, coords, tmp_dir, use_full_cands=False):
    shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir, exist_ok=True)
    with Pool(8) as pool:
        pool.map(rs2.inject_one_fil, [(tmp_dir, j[0], j[1], j[2], j[3], j[4]) for j in sim_jobs], chunksize=1)

    if use_full_cands:
        for j in sim_jobs:
            for cf in glob.glob(f'{FULL_DIR}/tx_{j[0]}*.cands'):
                dst = os.path.join(tmp_dir, os.path.basename(cf))
                if not os.path.exists(dst): os.symlink(cf, dst)
    else:
        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(rs2.run_tx_docker, [(tmp_dir, j[0]) for j in sim_jobs]))

    partner_ev_map = {}
    if use_full_cands:
        for j in sim_jobs:
            if j[0].startswith('adjs_') or 'partner' in j[0]:
                _, pevs = bec.parse_raw_and_cluster_blind(tmp_dir, j[0])
                partner_ev_map[j[1]] = pevs

    eval_args = []
    for j in sim_jobs:
        sn, bg_file, _, plist, _ = j
        if sn.startswith('adjs_') or 'partner' in plist[0]['suite']:
            continue
        p_evs = {plist[0]['adj_beam_file']: partner_ev_map[plist[0]['adj_beam_file']]} if plist[0].get('adj_beam_file') in partner_ev_map else None
        eval_args.append((tmp_dir, sn, bg_file, os.path.join(tmp_dir, f'{sn}.fil'), sib_cache, atnf_list, coords, p_evs))

    with Pool(12) as pool:
        s4_outs = pool.map(_w_s1_4, eval_args)
    with ThreadPoolExecutor(max_workers=6) as ex:
        s5_outs = list(ex.map(_w_s5, [(tmp_dir, sn, os.path.join(tmp_dir, f'{sn}.fil'), evs) for sn, _, evs in s4_outs]))
    shutil.rmtree(tmp_dir, ignore_errors=True)

    bg_by_sim = {j[0]: j[1] for j in sim_jobs}
    joint_v1, joint_v2, fair_v1, fair_v2 = {}, {}, {}, {}
    amb_all_tol, amb_v1_surv, amb_v2_surv = 0, 0, 0
    for sn, evs in s5_outs:
        pulses = by_sim[sn]
        ubg = bg_ev_by_file.get(bg_by_sim[sn], [])
        jrows = bec.strict_posthoc_truth_match(pulses, evs, untouched_bg_events=ubg)
        for r in jrows:
            joint_v1[int(r['pid'])] = int(r['clear_v1'])
            joint_v2[int(r['pid'])] = int(r['clear_v2'])
        m1, st1 = bec.match_single_version_fair(pulses, evs, 'pass_s5_v1', untouched_bg_events=ubg)
        m2, st2 = bec.match_single_version_fair(pulses, evs, 'pass_s5_v2', untouched_bg_events=ubg)
        fair_v1.update({int(k): v for k, v in m1.items()})
        fair_v2.update({int(k): v for k, v in m2.items()})
        amb_all_tol += st1['ambig_all_tol']
        amb_v1_surv += st1['ambig_surv_tol']
        amb_v2_surv += st2['ambig_surv_tol']

    all_pids = sorted(joint_v1.keys())
    diff_v1 = sum(1 for k in all_pids if joint_v1[k] != fair_v1[k])
    diff_v2 = sum(1 for k in all_pids if joint_v2[k] != fair_v2[k])
    res = {
        'n_pulses': len(all_pids),
        'joint_v1': sum(joint_v1.values()), 'fair_v1': sum(fair_v1.values()), 'diff_v1': diff_v1,
        'joint_v2': sum(joint_v2.values()), 'fair_v2': sum(fair_v2.values()), 'diff_v2': diff_v2,
        'ambig_all_ev_in_tol': amb_all_tol,
        'ambig_v1_final_in_tol': amb_v1_surv,
        'ambig_v2_final_in_tol': amb_v2_surv,
    }
    print(f'[{name}]', json.dumps(res), flush=True)
    return res


def main():
    t0 = time.time()
    print(f'[{time.strftime("%H:%M:%S")}] === Symmetric Fair-Matching Audit ===', flush=True)
    atnf_list = rs2.load_atnf_list()
    coords = cfg.load_beam_coords()

    # 1. Dev-1650
    dev_bg = list(csv.DictReader(open(os.path.join(cfg.MANIFESTS_DIR, 'stratified_15_backgrounds.tsv')), delimiter='\t'))
    dev_sib = json.load(open(os.path.join(CAL_DIR, 'bg15_sibling_events.json')))
    dev_ubg = json.load(open(f'{BLIND_DIR}/dev_bg15_events.json'))
    dev_jobs = rs2.build_schedule('full', dev_bg)
    dev_by_sim = defaultdict(list)
    for j in dev_jobs:
        for x in j[3]:
            x['sim_file'] = j[0]
            dev_by_sim[j[0]].append(x)
    # Use actual injected pulses saved from blind_dev_1650_per_pulse.tsv for exact field match
    dev_truth = list(csv.DictReader(open(os.path.join(cfg.RESULTS_DIR, 'blind_dev_1650_per_pulse.tsv')), delimiter='\t'))
    dev_by_sim_t = defaultdict(list)
    for r in dev_truth: dev_by_sim_t[r['sim_file']].append(r)
    dev_res = eval_suite('Dev_1650', dev_jobs, dev_by_sim_t, dev_ubg, dev_sib, atnf_list, coords, f'{BLIND_DIR}/tmp_fair_dev', use_full_cands=True)

    # 2. Held-Out-750
    ho_bg = list(csv.DictReader(open(os.path.join(cfg.MANIFESTS_DIR, 'heldout_15_backgrounds.tsv')), delimiter='\t'))
    ho_sib = {}
    for b in ho_bg:
        ho_sib.update(bec.get_sibling_events_for_bg(b['file'], cands_roots=[cfg.get_cands_root()]))
    ho_ubg = json.load(open(f'{BLIND_DIR}/heldout_bg15_events.json'))
    ho_truth = list(csv.DictReader(open(os.path.join(cfg.RESULTS_DIR, 'blind_heldout_750_per_pulse.tsv')), delimiter='\t'))
    ho_by_sim_t = defaultdict(list)
    for r in ho_truth: ho_by_sim_t[r['sim_file']].append(r)

    widths = [50.0, 100.0, 200.0, 350.0, 500.0]; dms = [200.0, 500.0, 1500.0, 3000.0, 5000.0]
    rng = np.random.default_rng(20261208)
    ho_jobs = []; pid = 20001
    for bi, b in enumerate(ho_bg):
        fn = b['file']; pt = b['pointing']; fil_p = cfg.resolve_fil_path(fn)
        for fi in range(2):
            morph = 'gaussian' if fi == 0 else 'scattered'; sn = f'ho_{bi:02d}_f{fi}'
            times = 65.0 + np.arange(25) * 76.0 + rng.uniform(-6.0, 6.0, size=25)
            pairs = [(w, dm) for w in widths for dm in dms]; rng.shuffle(pairs)
            plist = [{'pid': pid + k, 'suite': 'heldout_750', 'morphology': morph, 'stratum': b['stratum'], 'pointing': pt,
                      't_arr_s': round(float(times[k]), 2), 'straddles_20s': 0, 'dm_inj': dm, 'width_inj_ms': w,
                      'snr_inj': [10.0, 14.0, 20.0][(bi + k) % 3], 'adj_gain': 1.0} for k, (w, dm) in enumerate(pairs)]
            pid += 25
            ho_jobs.append((sn, fn, fil_p, plist, 9500 + bi * 10 + fi))
    ho_res = eval_suite('HeldOut_750', ho_jobs, ho_by_sim_t, ho_ubg, ho_sib, atnf_list, coords, f'{BLIND_DIR}/tmp_fair_ho', use_full_cands=False)

    # 3. Held-Out per-pointing net gain table directly from blind_heldout_750_per_pulse.tsv
    by_pt = defaultdict(lambda: [0, 0, 0])
    for r in ho_truth:
        by_pt[r['pointing']][0] += 1
        by_pt[r['pointing']][1] += int(r['clear_v1'])
        by_pt[r['pointing']][2] += int(r['clear_v2'])
    per_pt = {pt: {'n': v[0], 'v1': v[1], 'v2': v[2], 'net_gain': v[2] - v[1]} for pt, v in sorted(by_pt.items())}
    all_pos = all(v['net_gain'] > 0 for v in per_pt.values())
    print(f'Held-Out per-pointing strict positive gain across all {len(per_pt)}/15 pointings: {all_pos}', flush=True)

    out = {'dev_1650': dev_res, 'heldout_750': ho_res, 'heldout_per_pointing': per_pt, 'all_15_pointings_net_positive': all_pos}
    json.dump(out, open(f'{BLIND_DIR}/fair_matching_audit.json', 'w'), indent=2)
    print(f'Saved {BLIND_DIR}/fair_matching_audit.json in {time.time()-t0:.1f}s!', flush=True)


if __name__ == '__main__':
    main()
