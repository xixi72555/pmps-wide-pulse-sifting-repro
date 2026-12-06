#!/usr/bin/env python3
"""Phase 2: Brand-New Held-Out Blind Validation across 15 Disjoint Untouched PMPS Pointings.
- Selects 15 clean pointings completely disjoint from stratified_15_backgrounds.tsv (5 LOW, 5 MEDIUM, 5 HIGH).
- Runs frozen blind v1 & v2 pipeline on BOTH:
  (A) 15 untouched un-injected held-out backgrounds -> true out-of-sample FP / review burden
  (B) 750 blind held-out injections (50/pointing: 5 widths x 5 DMs [200..5000] x 2 morphologies [gaussian, scattered] @ SNR={10,14,20})
- Cleans up ALL temp .fil / .cands / rep dirs immediately after evaluation.
"""
import csv, glob, json, math, os, shutil, sys, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from multiprocessing import Pool
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
import repro_config as cfg
import pipeline
import select_backgrounds as sb_sel
import run_step2_calibration as rs2
import blind_eval_core as bec
from verify_all_ffa_matches import OUT_DIR, BASE, parse_fil_hdr, beam_char

CAL_DIR = cfg.get_cal_dir()
BLIND_DIR = cfg.get_blind_dir()
TMP_HO = os.path.join(BLIND_DIR, 'tmp_heldout')


def _worker_s1_to_s4(arg):
    sim_dir, sim_name, bg_file, fil_path, sib_cache, atnf_list, coords = arg
    n_raw, evs = bec.run_blind_stage1_to_stage4(
        fil_path, bg_file, sim_dir, sim_name, sib_cache, atnf_list, coords, partner_events=None
    )
    return sim_name, n_raw, evs


def _worker_replot(arg):
    sim_dir, sim_name, fil_path, evs = arg
    bec.run_blind_replot_for_file(sim_dir, sim_name, fil_path, evs)
    bec.finalize_stage5_blind_w50(fil_path, evs)
    return sim_name, evs


def select_heldout_15():
    out_tsv = os.path.join(BLIND_DIR, 'heldout_15_backgrounds.tsv')
    dev_rows = list(csv.DictReader(open(os.path.join(cfg.MANIFESTS_DIR, 'stratified_15_backgrounds.tsv')), delimiter='\t'))
    dev_pts = {r['pointing'] for r in dev_rows}
    dev_flds = {r['file'][:6] for r in dev_rows}
    ukp3_path = os.path.join(cfg.MANIFESTS_DIR, 'unified_known_pulsars_v3.tsv')
    if not os.path.exists(ukp3_path):
        ukp3_path = os.path.join(cfg.get_step3_dir(), 'unified_known_pulsars_v3.tsv')
    known_beams = {r['file'] for r in csv.DictReader(open(ukp3_path), delimiter='\t')} if os.path.exists(ukp3_path) else set()

    coords = cfg.load_beam_coords()

    atnf_pts = []
    with open(cfg.get_atnf_psrcat_path()) as f:
        for line in f:
            p = line.split()
            if len(p) >= 7 and p[5] != '*' and p[6] != '*':
                gl, gb = float(p[5]), float(p[6])
                if gl > 180.0: gl -= 360.0
                atnf_pts.append((gl, gb))
    atnf_arr = np.array(atnf_pts, dtype=np.float64)

    raw_cands_cnt = Counter()
    with open(f'{BASE}/all_0929_candidates.tsv') as f:
        for r in csv.DictReader(f, delimiter='\t'):
            raw_cands_cnt[r['file']] += 1
    ev_cnt = Counter()
    with open(f'{BASE}/all_0929_events.tsv') as f:
        for r in csv.DictReader(f, delimiter='\t'):
            ev_cnt[r['file']] += 1

    print('  Indexing wide_sop_td40 .cands once...', flush=True)
    td40_avail = {fn[:12] for fn in os.listdir(cfg.get_cands_root()) if fn.endswith('.cands')}
    eligible = []
    seen_pt = set(dev_pts)
    for fn, (gl, gb) in coords.items():
        fld = fn[:6]
        if not ('PM0025' <= fld <= 'PM0158'):
            continue
        if fn in known_beams or fn not in raw_cands_cnt:
            continue
        pt = pipeline.pointing_of(fn)
        if pt in seen_pt:
            continue
        cosb = math.cos(math.radians(gb))
        dmin = float(np.min(np.hypot((atnf_arr[:, 0] - gl) * cosb, atnf_arr[:, 1] - gb)))
        if dmin < 0.35:
            continue
        if fn not in td40_avail:
            continue
        all13 = all(os.path.exists(cfg.resolve_fil_path(f'{pt}{beam_char(b)}1')) for b in range(1, 14))
        if not all13:
            continue
        seen_pt.add(pt)
        eligible.append((raw_cands_cnt[fn], ev_cnt[fn], fn, pt, gl, gb))

    eligible.sort()
    # Filter exact stratum bands matching dev: LOW rc<=7, MED 8<=rc<=38, HIGH rc>=39
    low_c = [x for x in eligible if x[0] <= 7]
    mid_c = [x for x in eligible if 8 <= x[0] <= 38]
    high_c = [x for x in eligible if x[0] >= 39]
    rng = np.random.default_rng(20261207)
    def sample_pool(pool, n_take=30):
        idx = rng.choice(len(pool), size=min(n_take, len(pool)), replace=False)
        return [pool[i] for i in idx]

    print(f'  Eligible disjoint pools: LOW={len(low_c)} MED={len(mid_c)} HIGH={len(high_c)}', flush=True)
    cand_list = sample_pool(low_c, 30) + sample_pool(mid_c, 35) + sample_pool(high_c, 35)
    meta_map = {x[2]: x for x in cand_list}
    with Pool(16) as pool:
        measured = [m for m in pool.map(sb_sel.measure_bg_red_and_good, [x[2] for x in cand_list]) if m is not None]

    enriched = []
    for m in measured:
        rc, ec, fn, pt, gl, gb = meta_map[m['file']]
        enriched.append({**m, 'pointing': pt, 'l_deg': f'{gl:.3f}', 'b_deg': f'{gb:.3f}', 'n_raw_cands': rc, 'n_events': ec})

    low_p = sorted([x for x in enriched if x['n_raw_cands'] <= 7 and x['red_med'] <= 1.25], key=lambda x: (x['red_med'], x['n_raw_cands']))
    mid_p = sorted([x for x in enriched if 8 <= x['n_raw_cands'] <= 38 and 1.05 <= x['red_med'] <= 1.55], key=lambda x: abs(x['n_raw_cands'] - 20))
    high_p = sorted([x for x in enriched if x['n_raw_cands'] >= 39 and x['red_med'] >= 1.20], key=lambda x: -(x['n_raw_cands'] + 200 * x['red_med']))

    used_flds = set(dev_flds)
    def pick5(pool, tag):
        chosen = []
        for allow_dup_fld in (False, True):
            for x in pool:
                if x['file'] in {c['file'] for c in chosen}: continue
                fld = x['file'][:6]
                if not allow_dup_fld and fld in used_flds: continue
                used_flds.add(fld)
                chosen.append({**x, 'stratum': tag})
                if len(chosen) == 5:
                    return chosen
        return chosen

    sel = pick5(low_p, 'LOW') + pick5(mid_p, 'MEDIUM') + pick5(high_p, 'HIGH')
    assert len(sel) == 15, f'Only got {len(sel)} heldout BGs'
    cols = ['stratum','file','pointing','l_deg','b_deg','n_raw_cands','n_events','red_med','red_max','ngood_min','p0_mean','t_obs']
    with open(out_tsv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter='\t')
        w.writeheader()
        for r in sel:
            w.writerow({k: r[k] for k in cols})
    print(f'Selected 15 disjoint held-out pointings -> {out_tsv}', flush=True)
    for r in sel:
        print(f"  {r['stratum']:6s} | {r['file']} | rc={r['n_raw_cands']} | red={r['red_med']} | ngood={r['ngood_min']}", flush=True)
    return sel


def main():
    t0 = time.time()
    print(f'[{time.strftime("%H:%M:%S")}] === PHASE 2: Held-Out 15-Background Blind Validation ===', flush=True)
    bg_rows = select_heldout_15()

    # Cache sibling events for held-out pointings
    sib_cache = {}
    for b in bg_rows:
        sib_cache.update(bec.get_sibling_events_for_bg(b['file'], cands_roots=[cfg.get_cands_root()]))
        # Also include target beam's own untouched events in sib_cache if needed
    atnf_list = rs2.load_atnf_list()
    coords = cfg.load_beam_coords()

    shutil.rmtree(TMP_HO, ignore_errors=True)
    os.makedirs(TMP_HO, exist_ok=True)

    # A. Evaluate 15 untouched un-injected held-out backgrounds through frozen blind Stage 1-5
    bg_jobs = []
    for i, b in enumerate(bg_rows):
        fn = b['file']
        src_fil = cfg.resolve_fil_path(fn)
        sn = f'ho_ubg_{i:02d}'
        dst_fil = os.path.join(TMP_HO, f'{sn}.fil')
        os.symlink(src_fil, dst_fil)
        cf0 = bec._get_cands_index(cfg.get_cands_root()).get(fn); cfs = [cf0] if cf0 else []
        assert cfs, f'Missing .cands for held-out {fn}'
        shutil.copy2(cfs[0], os.path.join(TMP_HO, f'tx_{sn}_orig.cands'))
        bg_jobs.append((sn, fn, dst_fil))

    with Pool(12) as pool:
        bg_s4 = pool.map(_worker_s1_to_s4, [(TMP_HO, sn, fn, dst_fil, sib_cache, atnf_list, coords) for sn, fn, dst_fil in bg_jobs])
    rep_bg = [(TMP_HO, sn, dst_fil, evs) for (sn, _, evs), (_, _, dst_fil) in zip(bg_s4, bg_jobs)]
    with ThreadPoolExecutor(max_workers=6) as ex:
        bg_final = list(ex.map(_worker_replot, rep_bg))

    bg_ev_by_file = {}
    ho_fp_summary = {'n_backgrounds': 15, 'raw_cands': 0, 'events': 0, 's1': 0, 's2': 0, 's3': 0, 's3b': 0, 's4_v1': 0, 's4_v2': 0, 's5_v1': 0, 's5_v2': 0, 'old_baseline': 0}
    bg_ev_save = {}
    for (sn, n_raw, _), (_, evs), (_, fn, _) in zip(bg_s4, bg_final, bg_jobs):
        bg_ev_by_file[fn] = evs
        bg_ev_save[fn] = [{k: v for k, v in e.items() if k != 'raw_line'} for e in evs]
        ho_fp_summary['raw_cands'] += n_raw
        ho_fp_summary['events'] += len(evs)
        for k in ('s1','s2','s3','s3b','s4_v1','s4_v2','s5_v1','s5_v2'):
            ho_fp_summary[k] += sum(e[f'pass_{k}'] for e in evs)
        ho_fp_summary['old_baseline'] += sum(e['pass_old'] for e in evs)
    json.dump(ho_fp_summary, open(f'{BLIND_DIR}/heldout_bg15_blind_fp.json', 'w'), indent=2)
    json.dump(bg_ev_save, open(f'{BLIND_DIR}/heldout_bg15_events.json', 'w'))
    print('  Held-out untouched-15 FP summary:', ho_fp_summary, flush=True)

    # B. Construct 750-pulse held-out injection suite (30 temp files: 15 pointings x 2 files x 25 pulses)
    # File 0 per pointing: Gaussian 5W x 5DM [200, 500, 1500, 3000, 5000] @ SNR in {10, 14, 20}
    # File 1 per pointing: Scattered (or mix 15 Gauss + 10 Scattered so total 50/pointing = 750: 450 Gauss + 300 Scattered)
    widths = [50.0, 100.0, 200.0, 350.0, 500.0]
    dms = [200.0, 500.0, 1500.0, 3000.0, 5000.0]
    rng = np.random.default_rng(20261208)
    sim_jobs = []
    pid = 20001
    for bi, b in enumerate(bg_rows):
        fn = b['file']; pt = b['pointing']; fil_p = cfg.resolve_fil_path(fn)
        for fi in range(2):
            morph = 'gaussian' if fi == 0 else 'scattered'
            sn = f'ho_{bi:02d}_f{fi}'
            times = 65.0 + np.arange(25) * 76.0 + rng.uniform(-6.0, 6.0, size=25)
            pairs = [(w, dm) for w in widths for dm in dms]
            rng.shuffle(pairs)
            plist = []
            for k, (w, dm) in enumerate(pairs):
                snr_choice = [10.0, 14.0, 20.0][(bi + k) % 3]
                plist.append({
                    'pid': pid, 'suite': 'heldout_750', 'morphology': morph,
                    'stratum': b['stratum'], 'pointing': pt,
                    't_arr_s': round(float(times[k]), 2), 'straddles_20s': 0,
                    'dm_inj': dm, 'width_inj_ms': w, 'snr_inj': snr_choice, 'adj_gain': 1.0,
                })
                pid += 1
            sim_jobs.append((sn, fn, fil_p, plist, 9500 + bi * 10 + fi))

    inj_tasks = [(TMP_HO, j[0], j[1], j[2], j[3], j[4]) for j in sim_jobs]
    print(f'  Injecting 750 held-out pulses across {len(inj_tasks)} temp .fil files...', flush=True)
    with Pool(8) as pool:
        inj_res = pool.map(rs2.inject_one_fil, inj_tasks, chunksize=1)
    all_inj = [x for sub in inj_res for x in sub]
    by_sim = defaultdict(list)
    for x in all_inj:
        by_sim[x['sim_file']].append(x)

    tx_tasks = [(TMP_HO, j[0]) for j in sim_jobs]
    print(f'  Running TX Docker on {len(tx_tasks)} held-out .fil files...', flush=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(rs2.run_tx_docker, t) for t in tx_tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            sn, rc, dt = fut.result()
            if i % 10 == 0 or i == len(tx_tasks):
                print(f'    TX [{i}/{len(tx_tasks)}]', flush=True)

    with Pool(12) as pool:
        s4_outs = pool.map(_worker_s1_to_s4, [(TMP_HO, j[0], j[1], os.path.join(TMP_HO, f'{j[0]}.fil'), sib_cache, atnf_list, coords) for j in sim_jobs])
    rep_args = [(TMP_HO, sn, os.path.join(TMP_HO, f'{sn}.fil'), evs) for sn, _, evs in s4_outs]
    with ThreadPoolExecutor(max_workers=6) as ex:
        s5_outs = list(ex.map(_worker_replot, rep_args))
    evs_by_sim = {sn: evs for sn, evs in s5_outs}

    shutil.rmtree(TMP_HO, ignore_errors=True)
    print(f'  Cleaned up {TMP_HO}. Matching post-hoc against 750 held-out truth...', flush=True)

    final_rows = []
    bg_by_sim = {j[0]: j[1] for j in sim_jobs}
    for sn, evs in evs_by_sim.items():
        matched = bec.strict_posthoc_truth_match(by_sim[sn], evs, untouched_bg_events=bg_ev_by_file.get(bg_by_sim[sn], []))
        final_rows.extend(matched)

    final_rows.sort(key=lambda r: int(r['pid']))
    out_ho = f'{BLIND_DIR}/blind_heldout_750_per_pulse.tsv'
    with open(out_ho, 'w', newline='') as f:
        fns = list(dict.fromkeys(k for r in final_rows for k in r.keys()))
        w = csv.DictWriter(f, fieldnames=fns, delimiter='\t', restval='')
        w.writeheader(); w.writerows(final_rows)

    print(f'\n[{time.strftime("%H:%M:%S")}] === PHASE 2 Held-Out COMPLETE in {time.time()-t0:.1f}s ({len(final_rows)} pulses) ===', flush=True)
    for k in ('pass_tx','pass_s1','pass_s2','pass_s3','pass_s3b','pass_s4_v1','pass_s4_v2','pass_s5_v1','pass_s5_v2','clear_v1','clear_v2'):
        c = sum(int(r[k]) for r in final_rows)
        print(f'    {k:16s}: {c:3d} / {len(final_rows)} ({100*c/len(final_rows):.2f}%)', flush=True)
    for wv in widths:
        sub = [r for r in final_rows if float(r['width_inj_ms']) == wv]
        cv1 = sum(r['clear_v1'] for r in sub); cv2 = sum(r['clear_v2'] for r in sub)
        print(f'    W={wv:5.1f}ms: clear_v1={cv1}/{len(sub)} ({100*cv1/len(sub):.1f}%) -> clear_v2={cv2}/{len(sub)} ({100*cv2/len(sub):.1f}%)', flush=True)
    print('  Held-out rescue attribution:', Counter(r['rescued_by'] for r in final_rows if r['clear_v2'] == 1), flush=True)


if __name__ == '__main__':
    main()
