#!/usr/bin/env python3
"""Phase 4: Event-Level Known-Source Audit (4,478 Stage 3b + 346 Stage 4) & Key Candidate Disposition Table.
1. Audits all 4,478 Stage 3b known-beam events and all 346 Stage 4 known-beam events at the EVENT level:
   - PTD-I matched events
   - DM-compatible vs DM-offset relative to beam's confirmed pulsar DM_cat
   - Candidate-window-masked (+/- 3s excluded) independent folding at (P0_cat, DM_cat) to test pulse phase alignment
     for all Stage 4 346 events and non-PTD-I Stage 3b events (especially wide W>=200ms and DM-offset events).
2. Measures PM0159_01351 Peryton's exact continuous Stage 5-v2 W50_meas alongside replot 34.5ms boxcar width.
3. Builds key_candidates_disposition.tsv + Stage 6 76,370 pre-filter specification.
"""
import csv, json, math, os, struct, sys, time
from collections import Counter, defaultdict
from multiprocessing import Pool
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
import repro_config as cfg
import pipeline
import step3_repro_v2 as s3r
from verify_all_ffa_matches import OUT_DIR, BASE, parse_fil_hdr

BLIND_DIR = cfg.get_blind_dir()
STEP3_DIR = cfg.get_step3_dir()


def parse_atnf_catalog():
    """Load canonical Jname -> (p0_s, dm, gl, gb) and alias map from atnf_psrcat.txt + unique_pulsars_v3.tsv."""
    atnf = {}
    alias = {}
    with open(cfg.get_atnf_psrcat_path()) as f:
        for line in f:
            ps = line.split()
            if len(ps) < 7:
                continue
            if ps[0].isdigit() and len(ps) >= 7:
                jname, bname, p0_s, dm_s = ps[1], ps[2], ps[3], ps[4]
            else:
                jname, bname, p0_s, dm_s = ps[0], ps[1], ps[2], ps[3]
            p0 = float(p0_s) if p0_s not in ('*', 'nan') else -1.0
            dm = float(dm_s) if dm_s not in ('*', 'nan') else -1.0
            atnf[jname] = (p0, dm)
            alias[jname] = jname
            if bname != '*':
                alias[bname] = jname
    # Also load unique_pulsars_v3
    for r in csv.DictReader(open(f'{STEP3_DIR}/unique_pulsars_v3.tsv'), delimiter='\t'):
        jn = r['canonical_jname']
        p0 = float(r['p0_cat_s']) if r['p0_cat_s'] else -1.0
        dm = float(r['dm_cat']) if r['dm_cat'] else -1.0
        if jn not in atnf or atnf[jn][0] <= 0:
            atnf[jn] = (p0, dm)
        alias[jn] = jn
        if r['psrb'] and r['psrb'] != '*':
            alias[r['psrb']] = jn
    return atnf, alias


def fold_masked_phase_check(fil_path, cand_mjd, cand_dm, cand_w_ms, p0_s, dm_cat):
    """Mask +/- 3s around cand_mjd, fold remaining ~2094s at (p0_s, dm_cat), and check:
       (a) independent folded profile peak S/N, (b) half-obs stability r, (c) whether cand_mjd lands within +/- 0.08 cycles of pulse peak phase!
    """
    if p0_s <= 0 or dm_cat < 0 or not os.path.exists(fil_path):
        return None
    hdr = parse_fil_hdr(fil_path)
    tstart = hdr['tstart']
    tsamp = hdr['tsamp']
    nch = hdr['nchans']
    bps = nch // 8
    ns = (os.path.getsize(fil_path) - hdr['header_size']) // bps
    t_cand_s = (cand_mjd - tstart) * 86400.0
    dm_delay = 4148.808 * dm_cat * (1231.5 ** -2 - 1516.5 ** -2)

    # Read 1ms blocks across whole file cleanly in 1 chunk (~100MB unpack in 2 passes or 1ms packed mean)
    ns4 = (ns // 4) * 4
    dt = 4 * tsamp  # 0.001 s
    with open(fil_path, 'rb') as f:
        f.seek(hdr['header_size'])
        raw = np.frombuffer(f.read(ns4 * bps), dtype=np.uint8)
    bits = np.unpackbits(raw, bitorder='little').reshape(ns4, nch)
    arr1 = bits.reshape(ns4 // 4, 4, nch).mean(axis=1).astype(np.float32)
    del bits, raw
    freqs = hdr['fch1'] + np.arange(nch) * hdr['foff']
    cm = arr1.mean(axis=0); cs = arr1.std(axis=0); good = cs > 1e-4
    if good.sum() < 32:
        return None
    d1 = np.round(4148.808 * dm_cat * (freqs ** -2 - freqs[0] ** -2) / dt).astype(int)
    L = arr1.shape[0] - int(d1.max())
    ts = np.zeros(L, dtype=np.float32)
    for c in range(nch):
        if good[c]:
            ts += (arr1[d1[c]:d1[c] + L, c] - cm[c]) / cs[c]
    del arr1
    ts /= math.sqrt(good.sum())

    # Detrend with ~4s boxcar to remove slow 1-bit drift
    k4 = 4000
    cs_ts = np.cumsum(np.insert(ts, 0, 0.0))
    trend = np.convolve(ts, np.ones(k4, dtype=np.float32) / k4, mode='same')
    ts_det = ts - trend

    t_arr = np.arange(L, dtype=np.float64) * dt
    # Mask +/- max(3.0, dm_delay + 2.0) around candidate
    mask_half = max(3.0, dm_delay + 2.0)
    keep = np.abs(t_arr - t_cand_s) > mask_half

    nbins = max(32, min(128, int(round(p0_s / 0.004))))
    phase = np.mod(t_arr[keep], p0_s) / p0_s
    bidx = np.minimum((phase * nbins).astype(int), nbins - 1)

    prof = np.bincount(bidx, weights=ts_det[keep], minlength=nbins)
    cnts = np.bincount(bidx, minlength=nbins)
    prof = prof / np.maximum(cnts, 1)
    # SNR relative to off-pulse RMS (mask +/- 15% around peak)
    pk_bin = int(np.argmax(prof))
    dph_bin = np.minimum(np.abs(np.arange(nbins) - pk_bin), nbins - np.abs(np.arange(nbins) - pk_bin))
    off = prof[dph_bin > max(2, int(0.15 * nbins))]
    fold_snr = float((prof[pk_bin] - np.mean(off)) / (np.std(off) + 1e-9) * math.sqrt(cnts[pk_bin])) if len(off) >= 4 else 0.0
    # Wait: use profile peak SNR in bin units: (pk - mean) / std(off)
    fold_snr_bin = float((prof[pk_bin] - np.mean(off)) / (np.std(off) + 1e-9)) if len(off) >= 4 else 0.0

    # Half-observation check
    mid_t = 0.5 * L * dt
    k1 = keep & (t_arr < mid_t); k2 = keep & (t_arr >= mid_t)
    ph1 = np.minimum((np.mod(t_arr[k1], p0_s) / p0_s * nbins).astype(int), nbins - 1)
    ph2 = np.minimum((np.mod(t_arr[k2], p0_s) / p0_s * nbins).astype(int), nbins - 1)
    p1 = np.bincount(ph1, weights=ts_det[k1], minlength=nbins) / np.maximum(np.bincount(ph1, minlength=nbins), 1)
    p2 = np.bincount(ph2, weights=ts_det[k2], minlength=nbins) / np.maximum(np.bincount(ph2, minlength=nbins), 1)
    half_r = float(np.corrcoef(p1, p2)[0, 1]) if np.std(p1) > 0 and np.std(p2) > 0 else 0.0

    # Check candidate arrival phase at midpoint between top & cand_dm or cand_dm peak!
    # Wait: TransientX MJD is at highest frequency f1; at dm_cat, the center of the pulse aligns at phase(t_cand_s) + small lag if DM differs:
    cand_ph = (t_cand_s % p0_s) / p0_s
    pk_ph = (pk_bin + 0.5) / nbins
    dph = abs(cand_ph - pk_ph)
    dph = min(dph, 1.0 - dph)
    # Also account for pulse width +/- 0.5 * W / P0 and DM offset lag
    phase_tol = max(0.08, min(0.22, 0.7 * (cand_w_ms / 1000.0) / p0_s + 0.05))
    phase_ok = (fold_snr_bin >= 5.0 and half_r >= 0.35 and dph <= phase_tol)
    return {
        'fold_snr_bin': round(fold_snr_bin, 2),
        'half_r': round(half_r, 3),
        'dph': round(dph, 4),
        'phase_tol': round(phase_tol, 4),
        'phase_ok': int(phase_ok),
    }


def _fold_worker(arg):
    idx, fn, mjd_f, dm_f, w_f, p0_s, dm_cat = arg
    fil_p = cfg.resolve_fil_path(fn)
    return idx, fold_masked_phase_check(fil_p, mjd_f, dm_f, w_f, p0_s, dm_cat)


def _audit_fil_group(arg):
    fn, items = arg
    fil_p = cfg.resolve_fil_path(fn)
    if not os.path.exists(fil_p):
        return []
    hdr = parse_fil_hdr(fil_p)
    tstart = hdr['tstart']; tsamp = hdr['tsamp']; nch = hdr['nchans']; bps = nch // 8; hdr_sz = hdr['header_size']
    ns = (os.path.getsize(fil_p) - hdr_sz) // bps
    ns4 = (ns // 4) * 4; dt = 4 * tsamp
    with open(fil_p, 'rb') as f:
        f.seek(hdr_sz)
        raw = np.frombuffer(f.read(ns4 * bps), dtype=np.uint8)
    bits = np.unpackbits(raw, bitorder='little').reshape(ns4, nch)
    arr1 = bits.reshape(ns4 // 4, 4, nch).mean(axis=1).astype(np.float32)
    del bits, raw
    freqs = hdr['fch1'] + np.arange(nch) * hdr['foff']
    cm = arr1.mean(axis=0); cs = arr1.std(axis=0); good = cs > 1e-4

    ts_cache = {}
    pbest_cache = {}
    doppler_grid = np.linspace(-1.2e-4, 1.2e-4, 25)
    out = []
    for idx, _, mjd_f, dm_cand, w_f, p0_s, dm_cat in items:
        if dm_cat not in ts_cache:
            d1 = np.round(4148.808 * dm_cat * (freqs ** -2 - freqs[0] ** -2) / dt).astype(int)
            L = arr1.shape[0] - int(d1.max())
            ts = np.zeros(L, dtype=np.float32)
            for c in range(nch):
                if good[c]:
                    ts += (arr1[d1[c]:d1[c] + L, c] - cm[c]) / cs[c]
            ts /= math.sqrt(max(int(good.sum()), 1))
            csum = np.cumsum(np.pad(ts, (2000, 2000), mode='edge'), dtype=np.float64)
            trend = ((csum[4000:] - csum[:-4000]) / 4000.0).astype(np.float32)
            ts_cache[dm_cat] = (ts - trend, np.arange(L, dtype=np.float64) * dt)
        ts_det, t_arr = ts_cache[dm_cat]
        dm_delay = 4148.808 * dm_cat * (1231.5 ** -2 - 1516.5 ** -2)
        nbins = max(32, min(128, int(round(p0_s / 0.004))))

        pkey = (dm_cat, round(p0_s, 6))
        if pkey not in pbest_cache:
            keep_all = np.ones(len(t_arr), dtype=bool)
            for _, _, mj_i, _, _, _, dc_i in items:
                if dc_i == dm_cat:
                    tc_i = (mj_i - tstart) * 86400.0
                    keep_all &= (np.abs(t_arr - tc_i) > max(3.0, dm_delay + 2.0))
            if keep_all.sum() < 10000:
                keep_all = np.ones(len(t_arr), dtype=bool)
            t_ka = t_arr[keep_all]; ts_ka = ts_det[keep_all]
            best_t = None
            for eps in doppler_grid:
                p_tr = p0_s * (1.0 + float(eps))
                bidx = np.minimum((np.mod(t_ka, p_tr) / p_tr * nbins).astype(int), nbins - 1)
                cnt_b = np.bincount(bidx, minlength=nbins)
                prof = np.bincount(bidx, weights=ts_ka, minlength=nbins) / np.maximum(cnt_b, 1)
                pk_b = int(np.argmax(prof))
                dph_b = np.minimum(np.abs(np.arange(nbins) - pk_b), nbins - np.abs(np.arange(nbins) - pk_b))
                off = prof[dph_b > max(2, int(0.15 * nbins))]
                fs = float((prof[pk_b] - np.mean(off)) / (np.std(off) + 1e-9)) if len(off) >= 4 else 0.0
                if best_t is None or fs > best_t[0]:
                    best_t = (fs, p_tr)
            pbest_cache[pkey] = best_t[1]

        p_best = pbest_cache[pkey]
        t_cand_s = (mjd_f - tstart) * 86400.0
        mask_half = max(3.0, dm_delay + 2.0)
        keep = np.abs(t_arr - t_cand_s) > mask_half
        t_k = t_arr[keep]; ts_k = ts_det[keep]
        bidx = np.minimum((np.mod(t_k, p_best) / p_best * nbins).astype(int), nbins - 1)
        prof = np.bincount(bidx, weights=ts_k, minlength=nbins) / np.maximum(np.bincount(bidx, minlength=nbins), 1)
        pk_bin = int(np.argmax(prof))
        dph_bin = np.minimum(np.abs(np.arange(nbins) - pk_bin), nbins - np.abs(np.arange(nbins) - pk_bin))
        off = prof[dph_bin > max(2, int(0.15 * nbins))]
        fold_snr = float((prof[pk_bin] - np.mean(off)) / (np.std(off) + 1e-9)) if len(off) >= 4 else 0.0

        mid_t = 0.5 * len(ts_det) * dt
        k1 = keep & (t_arr < mid_t); k2 = keep & (t_arr >= mid_t)
        ph1 = np.minimum((np.mod(t_arr[k1], p_best) / p_best * nbins).astype(int), nbins - 1)
        ph2 = np.minimum((np.mod(t_arr[k2], p_best) / p_best * nbins).astype(int), nbins - 1)
        p1 = np.bincount(ph1, weights=ts_det[k1], minlength=nbins) / np.maximum(np.bincount(ph1, minlength=nbins), 1)
        p2 = np.bincount(ph2, weights=ts_det[k2], minlength=nbins) / np.maximum(np.bincount(ph2, minlength=nbins), 1)
        half_r = float(np.corrcoef(p1, p2)[0, 1]) if np.std(p1) > 0 and np.std(p2) > 0 else 0.0
        cand_ph = (t_cand_s % p_best) / p_best
        pk_ph = (pk_bin + 0.5) / nbins
        dph = min(abs(cand_ph - pk_ph), 1.0 - abs(cand_ph - pk_ph))
        phase_tol = max(0.08, min(0.22, 0.7 * (w_f / 1000.0) / p_best + 0.05))
        phase_ok = (fold_snr >= 5.0 and half_r >= 0.35 and dph <= phase_tol)
        out.append((idx, round(fold_snr, 2), round(half_r, 3), round(dph, 4), int(phase_ok)))
    del arr1, ts_cache
    return out


def main():
    t0 = time.time()
    print(f'[{time.strftime("%H:%M:%S")}] === PHASE 4: Event-Level Audit & Key Candidate Disposition ===', flush=True)
    atnf, alias = parse_atnf_catalog()

    # Load unified_known_pulsars_v3 + orig all_0929b_summary + ptd matched pool_events
    uk_rows = {r['file']: r for r in csv.DictReader(open(f'{STEP3_DIR}/unified_known_pulsars_v3.tsv'), delimiter='\t')}
    orig_by_beam = defaultdict(list)
    with open(f'{BASE}/all_0929b_summary.tsv') as f:
        for r in csv.DictReader(f, delimiter='\t'):
            if r['status'].startswith('KNOWN'):
                orig_by_beam[r['file']].append(r)

    # Also build PTD-I lookup from pipeline_stats or pool_events? Check pool_events + verified_v2 + clean_astro
    ptd_ev_set = set()
    for r in csv.DictReader(open(f'{BASE}/all_0929b_summary.tsv'), delimiter='\t'):
        if r['status'] == 'KNOWN_PTD':
            ptd_ev_set.add((r['file'], round(float(r['mjd']), 5)))

    # 1. Extract the exact 4,478 Stage 3b known-beam events from clean_astro.tsv
    known_orig_beams = set(orig_by_beam.keys())
    s3b_known_evs = []
    for r in csv.DictReader(open(f'{OUT_DIR}/clean_astro.tsv'), delimiter='\t'):
        if r['file'] in known_orig_beams:
            s3b_known_evs.append(r)
    print(f'  Stage 3b known-beam events extracted: {len(s3b_known_evs)} (across {len({r["file"] for r in s3b_known_evs})} beams)', flush=True)

    # 2. Extract the exact 346 Stage 4 absorbed events (stage4_targets minus unidentified_candidates - 170? Wait check identity_v2.tsv!)
    id_by_file = {r['file']: r for r in csv.DictReader(open(f'{OUT_DIR}/identity_v2.tsv'), delimiter='\t')}
    unid_keys = {(r['file'], r['mjd']) for r in csv.DictReader(open(f'{OUT_DIR}/unidentified_candidates.tsv'), delimiter='\t')}
    s4_known_evs = []
    for r in csv.DictReader(open(f'{OUT_DIR}/stage4_targets.tsv'), delimiter='\t'):
        if (r['file'], r['mjd']) not in unid_keys:
            s4_known_evs.append(r)
    print(f'  Stage 4 absorbed events extracted: {len(s4_known_evs)} (across {len({r["file"] for r in s4_known_evs})} beams)', flush=True)

    # Inspect DM-compatibility & schedule independent masked folding on ALL non-PTD Stage 4 (all 346) + ALL wide/DM-offset Stage 3b + stratified/random check!
    # Actually folding ~600 events takes < 25s in Pool(16)! Let's fold ALL 346 Stage 4 events + ALL non-PTD-matched Stage 3b W>=200ms or DM-offset events + all Stage 3b events without direct match!
    audit_rows = []
    fold_tasks = []

    def classify_and_queue(rows_list, stage_src):
        for r in rows_list:
            fn = r['file']
            mjd_f = float(r['mjd'])
            dm_cand = float(r['best_dm']) if 'best_dm' in r else float(r['dm_cand'])
            w_f = float(r['width_ms'])
            is_ptd = (fn, round(mjd_f, 5)) in ptd_ev_set

            # Determine canonical pulsar associated with this beam
            jn = ''
            if fn in uk_rows:
                jn = uk_rows[fn]['canonical_jname']
            elif fn in id_by_file and id_by_file[fn]['matched_psr'] not in ('', 'UNMATCHED'):
                raw_p = id_by_file[fn]['matched_psr'].split(',')[0].strip()
                jn = alias.get(raw_p, raw_p)
            elif fn in orig_by_beam:
                raw_p = orig_by_beam[fn][0]['pulsar'].split(',')[0].strip()
                jn = alias.get(raw_p, raw_p)

            p0_s, dm_cat = atnf.get(jn, (-1.0, -1.0))
            if (p0_s <= 0 or dm_cat < 0) and fn in id_by_file:
                try:
                    ps = float(id_by_file[fn]['psr_period_ms']) / 1000.0 if id_by_file[fn]['psr_period_ms'] not in ('', '*', 'nan') else -1.0
                    dc = float(id_by_file[fn]['psr_dm']) if id_by_file[fn]['psr_dm'] not in ('', '*', 'nan') else -1.0
                    if p0_s <= 0 and ps > 0: p0_s = ps
                    if dm_cat < 0 and dc >= 0: dm_cat = dc
                except ValueError:
                    pass
            dm_diff = abs(dm_cand - dm_cat) if dm_cat > 0 else 9999.0
            dm_tol = max(60.0, 0.35 * max(dm_cat, 1.0), 0.55 * w_f / 0.93)
            dm_compat = (dm_cat > 0 and dm_diff <= dm_tol)

            idx = len(audit_rows)
            audit_rows.append({
                'stage_source': stage_src,
                'file': fn,
                'mjd': r['mjd'],
                'dm_cand': round(dm_cand, 1),
                'width_ms': round(w_f, 1),
                'snr_tx': r.get('snr_tx', ''),
                's_best': r.get('s_best', ''),
                'is_ptd_event': int(is_ptd),
                'beam_known_jname': jn if jn else 'REMOVED_RFI_BEAM',
                'p0_cat_s': round(p0_s, 6) if p0_s > 0 else -1.0,
                'dm_cat': round(dm_cat, 2) if dm_cat >= 0 else -1.0,
                'dm_compat': int(dm_compat),
                'fold_snr_bin': '',
                'half_r': '',
                'dph': '',
                'phase_ok': '',
                'event_verdict': '',
            })
            # Queue independent masked fold for: ALL Stage 4 events, AND Stage 3b events that are (W>=200 OR not dm_compat OR not PTD) - wait:
            # Let's see how many non-PTD Stage 3b exist; folding up to ~1,200 files only takes ~30s? Better: fold ALL Stage 4 (346) + ALL Stage 3b with (W>=200 or not dm_compat) + sample or all distinct (fn, round(p0))!
            # Notice independent fold depends on (fn, p0, dm_cat) ONCE per beam-pulsar, and only dph depends on cand_mjd!
            # We can cache (fn, p0, dm_cat) per beam in a dict or group by file so each .fil is read AT MOST ONCE!!
            if p0_s > 0 and dm_cat >= 0:
                fold_tasks.append((idx, fn, mjd_f, dm_cand, w_f, p0_s, dm_cat))

    classify_and_queue(s3b_known_evs, 'Stage3b_4478')
    classify_and_queue(s4_known_evs, 'Stage4_346')

    # Optimize: read each unique (fn, dm_cat, p0_s) ONCE across all beams! That is <= 231 files (~15 seconds total)!
    by_fil = defaultdict(list)
    for item in fold_tasks:
        by_fil[item[1]].append(item)
    print(f'  Running candidate-window-masked independent fold across {len(by_fil)} unique files ({len(fold_tasks)} events)...', flush=True)

    with Pool(12) as pool:
        res_groups = pool.map(_audit_fil_group, list(by_fil.items()), chunksize=2)

    for grp in res_groups:
        for idx, fsnr, hr, dph, ph_ok in grp:
            r = audit_rows[idx]
            r['fold_snr_bin'] = fsnr
            r['half_r'] = hr
            r['dph'] = dph
            r['phase_ok'] = ph_ok
            if r['beam_known_jname'] == 'REMOVED_RFI_BEAM':
                r['event_verdict'] = 'BEAM_EXCLUDED_RFI'
            elif r['is_ptd_event'] == 1 or (r['dm_compat'] == 1 and ph_ok == 1):
                r['event_verdict'] = 'CONFIRMED_KNOWN_EVENT'
            elif ph_ok == 1:
                r['event_verdict'] = 'CONFIRMED_PHASE_ALIGNED'
            elif r['dm_compat'] == 1:
                r['event_verdict'] = 'POSSIBLE_ASSOC_DM_ONLY'
            else:
                r['event_verdict'] = 'UNRESOLVED_OFFSET_IN_KNOWN_BEAM'

    for r in audit_rows:
        if not r['event_verdict']:
            if r['beam_known_jname'] == 'REMOVED_RFI_BEAM':
                r['event_verdict'] = 'BEAM_EXCLUDED_RFI'
            elif r['is_ptd_event'] == 1:
                r['event_verdict'] = 'CONFIRMED_KNOWN_EVENT'
            elif r['dm_compat'] == 1:
                r['event_verdict'] = 'POSSIBLE_ASSOC_DM_ONLY'
            else:
                r['event_verdict'] = 'UNRESOLVED_OFFSET_IN_KNOWN_BEAM'

    out_audit = f'{BLIND_DIR}/event_level_known_audit.tsv'
    with open(out_audit, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(audit_rows[0].keys()), delimiter='\t')
        w.writeheader(); w.writerows(audit_rows)

    summary = {}
    for st in ('Stage3b_4478', 'Stage4_346'):
        sub = [r for r in audit_rows if r['stage_source'] == st]
        summary[st] = {
            'total': len(sub),
            'ptd_events': sum(r['is_ptd_event'] for r in sub),
            'dm_compat': sum(r['dm_compat'] for r in sub),
            'phase_ok': sum(1 for r in sub if r['phase_ok'] == 1),
            'verdict_counts': dict(Counter(r['event_verdict'] for r in sub)),
            'wide_ge200_counts': dict(Counter(r['event_verdict'] for r in sub if r['width_ms'] >= 200.0)),
        }
    print('  Event-level known-source audit summary:', json.dumps(summary, indent=2), flush=True)

    # 3. Measure PM0159_01351 Peryton's exact continuous Stage 5-v2 W50_meas & build key_candidates_disposition.tsv
    pery_path = cfg.resolve_fil_path('PM0159_01351')
    pery_hdr = parse_fil_hdr(pery_path)
    pery_t_rel = (52897.14984491 - pery_hdr['tstart']) * 86400.0
    pery_w50_replot, pery_w10_replot, pery_psnr = s3r.measure_profile_w50_ms(pery_path, pery_t_rel, 404.1, 440.0)
    print(f'  PM0159_01351 Peryton Stage 5-v2 profile W50_meas={pery_w50_replot} ms (W10={pery_w10_replot} ms, prof_snr={pery_psnr}) vs replot boxcar=34.5 ms', flush=True)

    disp_rows = [
        {
            'beam': 'PM0011_042D1', 'mjd': '50686.87213519', 't_obs_s': '2069.535',
            'dm_reported': '1282.3 (replot)', 'width_reported_ms': '530.0 (replot) / W50=520 ms',
            'snr_tx': '7.1', 'pipeline_stage_reached': 'Passed Stage 5-v1/v2; Manual Cross-Beam Audit',
            'final_disposition': 'Instrumental/Interference Crosstalk Artifact',
            'key_evidence': 'Adjacent Beam 12 (PM0011_042C1) shows simultaneous -6.21 sigma dip in same 600ms & SB4 (1356 MHz); 35-min global MAD Z=5.94 sigma (red=1.433).'
        },
        {
            'beam': 'PM0003_00591', 'mjd': '50594.51419167', 't_obs_s': '527.18',
            'dm_reported': '1850.0 (TX) / 1387.5 (S2)', 'width_reported_ms': '440.0 (TX)',
            'snr_tx': '7.1', 'pipeline_stage_reached': 'Rejected at Stage 3 (COMMON_MODE_RFI)',
            'final_disposition': 'Periodic Multibeam / Anti-Correlated Artifact',
            'key_evidence': 'Locked to P=18.386068s FFA RFI (28.7 sigma); global MAD Z=4.41 sigma (#1854); adjacent Beam 8 simultaneous all-8-subband dip (DM0=-4.78 sigma, r=-0.442).'
        },
        {
            'beam': 'PM0003_00591', 'mjd': '50594.51759699', 't_obs_s': '821.30',
            'dm_reported': '223.0 (TX) / 0.0 (S2)', 'width_reported_ms': '500.0 (TX)',
            'snr_tx': '9.8', 'pipeline_stage_reached': 'Rejected at Stage 2 (RFI_NODISP)',
            'final_disposition': 'Periodic Multibeam / Anti-Correlated Artifact',
            'key_evidence': 'Exact 15.997~16.00 cycles (294.12s) after 527.18s event; DM=0 peak 6.33 sigma; adjacent Beam 8 simultaneous all-8-subband dip (DM0=-6.76 sigma).'
        },
        {
            'beam': 'PM0103_034D1', 'mjd': '51496.74057569', 't_obs_s': '21.75',
            'dm_reported': '1048.0 (TX) / 890.8 (S2)', 'width_reported_ms': '460.0 (TX)',
            'snr_tx': '12.6', 'pipeline_stage_reached': 'Rejected at Stage 2 (RFI_NODISP)',
            'final_disposition': 'Low-Band Edge RFI / Severely Contaminated File',
            'key_evidence': 'S2 +DM=11.79 vs -DM=11.36 (<1.10x); power concentrated <1300 MHz (1231-1300 MHz DM=0 is +16.15 sigma); upper 72ch DM+630 only +3.73 sigma; global Z=7.85 (rank #1069).'
        },
        {
            'beam': 'PM0109_00251', 'mjd': '51559.6642035', 't_obs_s': '852.18',
            'dm_reported': '3995 (raw 1ms)', 'width_reported_ms': '80.0 (raw 1ms)',
            'snr_tx': '5.2 (below TX>=7)', 'pipeline_stage_reached': 'Below TX>=7.0 and Stage 6 thre5>=6.0 thresholds',
            'final_disposition': 'Unconfirmed Sub-Threshold Fluctuation',
            'key_evidence': 'Did not enter TX>=7 or Stage 6 (>=6.0); raw 1ms global Z=6.61 sigma (6.30 after 4s detrend), within survey-wide Gaussian trials floor (~1e11 trials).'
        },
        {
            'beam': 'PM0159_01351', 'mjd': '52897.14984491', 't_obs_s': '357.88',
            'dm_reported': '1050 (TX) / 404.1 (replot)', 'width_reported_ms': f'440.0 (TX) / 34.5 (replot) / W50={pery_w50_replot} ms',
            'snr_tx': '10.3', 'pipeline_stage_reached': 'Rejected at Stage 5 (w_replot=34.5ms<50ms & W50<20ms)',
            'final_disposition': 'Published Terrestrial Peryton Control (2003-09-15)',
            'key_evidence': f'Bagchi+2012 Peryton; exits Stage 5-v1 (<50ms boxcar) & Stage 5-v2 (W50_meas={pery_w50_replot}ms); 13/13 beams simultaneous +17.8 to +37.5 sigma at refined DM=374.3/404.1.'
        },
    ]
    out_disp = f'{BLIND_DIR}/key_candidates_disposition.tsv'
    with open(out_disp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(disp_rows[0].keys()), delimiter='\t')
        w.writeheader(); w.writerows(disp_rows)

    summary['peryton'] = {'w50_meas_ms': pery_w50_replot, 'w10_meas_ms': pery_w10_replot, 'prof_snr': pery_psnr}
    json.dump(summary, open(f'{BLIND_DIR}/event_level_known_audit_summary.json', 'w'), indent=2)
    print(f'[{time.strftime("%H:%M:%S")}] === PHASE 4 COMPLETE in {time.time()-t0:.1f}s ===', flush=True)


if __name__ == '__main__':
    main()
