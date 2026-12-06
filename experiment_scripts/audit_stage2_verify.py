#!/usr/bin/env python3
"""Fixed physical DM + broadband + negative-DM verifier for wide pulses (50-500 ms).

Fixes all bugs in pipeline.py stage_dm:
  1. Safe file-boundary clamping in read_window (no reshape crash near edges)
  2. Per-channel mean subtraction & dead-channel masking
  3. 1 ms downsampling + fixed central 8.0 s window + mode='valid' boxcar + off-pulse MAD
  4. No DM=1000 ceiling (scans around dm0 up to 8600+)
  5. Width-aware DM tolerance + negative-DM symmetry check + 4-subband broadbandness check
"""
import argparse
import csv
import os
import struct
import sys
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
import repro_config as cfg  # noqa: E402
import pipeline  # noqa: E402

BASE = cfg.get_base_dir()
OUT_DIR = cfg.get_out_dir()
TS_DS = 0.001  # 1 ms (downsample factor 4 from 0.25 ms)


def read_window_safe(path, s_center, nwin):
    """Read nwin samples centered at s_center, safely clamped to file bounds."""
    with open(path, "rb") as f:
        raw = f.read(4096)
        pos = 0
        while True:
            n = struct.unpack("I", raw[pos:pos + 4])[0]
            nm = raw[pos + 4:pos + 4 + n].decode("latin-1")
            pos += 4 + n
            if nm == "HEADER_START":
                continue
            if nm == "HEADER_END":
                break
            if nm in ("rawdatafile", "source_name"):
                sl = struct.unpack("I", raw[pos:pos + 4])[0]
                pos += 4 + sl
            elif nm in ("az_start", "za_start", "src_raj", "src_dej", "tsamp", "fch1", "foff", "tstart", "period"):
                pos += 8
            else:
                pos += 4
        hs = pos
        f.seek(0, 2)
        fsize = f.tell()
        total_samples = (fsize - hs) * 8 // 96
        s0 = max(s_center - nwin // 2, 0)
        s1 = min(s0 + nwin, total_samples)
        n_actual = s1 - s0
        if n_actual < int(1.5 / pipeline.TSAMP):
            return None, s0
        f.seek(hs + s0 * 96 // 8)
        nbytes = (n_actual * 96 + 7) // 8
        rd = f.read(nbytes)
    bits = np.unpackbits(np.frombuffer(rd, dtype=np.uint8), bitorder="little").astype(np.float32)
    need = n_actual * 96
    if len(bits) < need:
        n_actual = len(bits) // 96
        need = n_actual * 96
    if n_actual < int(1.5 / pipeline.TSAMP):
        return None, s0
    return bits[:need].reshape(n_actual, 96).T, s0


def verify_one_pulse(path, s_center, dm0, w_ms):
    """Evaluate DM curve, negative-DM symmetry, and sub-band broadbandness."""
    win_s = 8.0
    max_dm_try = max(dm0 * 1.5, 220.0)
    max_sweep_s = 0.00095 * max_dm_try + 0.5
    tot_s = min(win_s + 2.0 * max_sweep_s, 24.0)
    nwin = int(tot_s / pipeline.TSAMP)

    res = read_window_safe(path, s_center, nwin)
    if res[0] is None:
        return dict(verdict="ERR_SHORT", best_dm=-1.0, s_best=0.0, s_dm0=0.0, s_neg=0.0,
                    max_ch_frac=1.0, n_sb_pos=0)
    data, _ = res
    data = data - data.mean(axis=1, keepdims=True)
    ch_std = data.std(axis=1)
    good = ch_std > 0.05
    if int(good.sum()) < 48:
        return dict(verdict="ERR_DEADCH", best_dm=-1.0, s_best=0.0, s_dm0=0.0, s_neg=0.0,
                    max_ch_frac=1.0, n_sb_pos=0)
    data[~good] = 0.0

    n_ds = data.shape[1] // 4
    if n_ds < 1200:
        return dict(verdict="ERR_SHORT", best_dm=-1.0, s_best=0.0, s_dm0=0.0, s_neg=0.0,
                    max_ch_frac=1.0, n_sb_pos=0)
    d_ds = data[:, :n_ds * 4].reshape(96, n_ds, 4).sum(axis=2)

    w_ds = max(int(round(w_ms)), 1)
    pad = min(int(max_sweep_s / TS_DS), max((n_ds - max(2000, w_ds + 500)) // 2, 0))
    inner_len = n_ds - 2 * pad
    if inner_len <= w_ds + 200:
        pad = max((n_ds - (w_ds + 1000)) // 2, 0)
        inner_len = n_ds - 2 * pad
    if inner_len <= w_ds + 100:
        return dict(verdict="ERR_SHORT", best_dm=-1.0, s_best=0.0, s_dm0=0.0, s_neg=0.0,
                    max_ch_frac=1.0, n_sb_pos=0)

    kernel = np.ones(w_ds, dtype=np.float32) / w_ds

    def snr_at_dm(dm):
        delays = np.round(pipeline.K * dm * (1.0 / pipeline.FREQ**2 - 1.0 / pipeline.FREQ[0]**2) / TS_DS).astype(int)
        dd = np.empty((96, inner_len), dtype=np.float32)
        for i, d in enumerate(delays):
            st = pad + d
            if st < 0 or st + inner_len > n_ds:
                dd[i] = np.roll(d_ds[i], -d)[pad:pad + inner_len]
            else:
                dd[i] = d_ds[i, st:st + inner_len]
        prof = dd.sum(axis=0)
        sm = np.convolve(prof, kernel, mode="valid")
        pk = int(np.argmax(sm))
        mask = np.ones(len(sm), dtype=bool)
        mask[max(0, pk - 2 * w_ds):min(len(sm), pk + 2 * w_ds + 1)] = False
        off = sm[mask] if int(mask.sum()) > 100 else sm
        med = np.median(off)
        mad = np.median(np.abs(off - med)) * 1.4826
        if mad <= 0:
            return 0.0, pk, dd
        return float((sm[pk] - med) / mad), pk, dd

    if dm0 <= 100.0:
        grid = np.arange(0.0, 221.0, 10.0)
    elif dm0 <= 1000.0:
        grid = np.concatenate([[0.0], np.linspace(max(10.0, dm0 * 0.5), dm0 * 1.5, 15)])
    else:
        grid = np.concatenate([[0.0], np.linspace(dm0 * 0.65, dm0 * 1.35, 15)])

    best_s, best_dm, best_pk, best_dd = -1.0, 0.0, 0, None
    s_dm0 = 0.0
    for dm in grid:
        s, pk, dd = snr_at_dm(float(dm))
        if dm == 0.0:
            s_dm0 = s
        if s > best_s:
            best_s, best_dm, best_pk, best_dd = s, float(dm), pk, dd

    s_neg, _, _ = snr_at_dm(-best_dm) if best_dm > 0.0 else (s_dm0, 0, None)

    max_ch_frac = 1.0
    n_sb_pos = 0
    if best_dd is not None:
        win = best_dd[:, best_pk:best_pk + w_ds]
        ch_flux = win.sum(axis=1)
        tot = float(ch_flux.sum())
        if tot > 0.0:
            max_ch_frac = float(np.max(ch_flux) / tot)
        for q in range(4):
            sub_prof = best_dd[q * 24:(q + 1) * 24].sum(axis=0)
            sm = np.convolve(sub_prof, kernel, mode="valid")
            mask = np.ones(len(sm), dtype=bool)
            mask[max(0, best_pk - 2 * w_ds):min(len(sm), best_pk + 2 * w_ds + 1)] = False
            off = sm[mask] if int(mask.sum()) > 100 else sm
            med = np.median(off)
            mad = np.median(np.abs(off - med)) * 1.4826
            sb_snr = float((sm[best_pk] - med) / mad) if mad > 0 else 0.0
            if sb_snr > 1.8:
                n_sb_pos += 1

    dm_tol = max(60.0, 0.45 * dm0, 0.55 * w_ms / 0.93)
    if (
        best_dm >= 15.0
        and abs(best_dm - dm0) <= dm_tol
        and best_s >= 6.5
        and best_s > s_dm0 * 1.04
        and best_s > s_neg * 1.10
        and max_ch_frac < 0.15
        and n_sb_pos >= 3
    ):
        verdict = "REAL_V2"
    elif max_ch_frac >= 0.15 or n_sb_pos < 3:
        verdict = "NARROWBAND_RFI"
    elif best_dm < 15.0 or best_s <= s_dm0 * 1.04 or best_s <= s_neg * 1.10:
        verdict = "RFI_NODISP"
    else:
        verdict = "WEAK_V2"

    return dict(
        verdict=verdict,
        best_dm=round(best_dm, 1),
        s_best=round(best_s, 2),
        s_dm0=round(s_dm0, 2),
        s_neg=round(s_neg, 2),
        max_ch_frac=round(max_ch_frac, 3),
        n_sb_pos=n_sb_pos,
    )


def _worker(arg):
    fn, mjd_str, dm0, w_ms, snr, dm_hits, beam, n_beams, pool, orig_status, tstart = arg
    path = cfg.resolve_fil_path(fn)
    if not os.path.exists(path):
        return (fn, mjd_str, dm0, w_ms, snr, dm_hits, beam, n_beams, pool, orig_status,
                -1.0, 0.0, 0.0, 0.0, 1.0, 0, "NOFILE")
    s_center = int((float(mjd_str) - tstart) * 86400.0 / pipeline.TSAMP)
    r = verify_one_pulse(path, s_center, dm0, w_ms)
    return (
        fn, mjd_str, dm0, w_ms, snr, dm_hits, beam, n_beams, pool, orig_status,
        r["best_dm"], r["s_best"], r["s_dm0"], r["s_neg"], r["max_ch_frac"], r["n_sb_pos"], r["verdict"],
    )


def run_selftest():
    meta = pipeline.load_meta(f"{BASE}/file_meta_all.txt")
    print("=== SELFTEST 1: 4 injected 300/500ms pulses (must be 4/4 REAL_V2) ===")
    inj = f"{BASE}/PM0025_00111_inj_long.fil"
    inj_pass = 0
    for t_arr, dm0, w_ms in [(90.0, 100.0, 300.0), (120.0, 400.0, 500.0), (150.0, 800.0, 300.0), (180.0, 200.0, 500.0)]:
        r = verify_one_pulse(inj, int(t_arr / pipeline.TSAMP), dm0, w_ms)
        print(f"  INJ t={t_arr} DM={dm0} W={w_ms} -> {r}")
        if r["verdict"] == "REAL_V2":
            inj_pass += 1

    print("\n=== SELFTEST 2: 4 low-DM KNOWN_PTD + PM0089_007B1 (must be 5/5 REAL_V2) ===")
    real_targets = [
        ("PM0089_007B1", 51376.54165486, 172.9, 65.0),
    ]
    seen_p = set()
    with open(f"{BASE}/all_0929b_summary.tsv") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["status"] == "KNOWN_PTD" and 15 <= float(row["dm"]) <= 80 and row["file"] not in seen_p:
                seen_p.add(row["file"])
                real_targets.append((row["file"], float(row["mjd"]), float(row["dm"]), float(row["width_ms"])))
                if len(seen_p) >= 4:
                    break
    real_pass = 0
    for fn, mjd, dm0, w_ms in real_targets:
        path = cfg.resolve_fil_path(fn)
        s_c = int((mjd - meta[fn][0]) * 86400.0 / pipeline.TSAMP)
        r = verify_one_pulse(path, s_c, dm0, w_ms)
        print(f"  REAL {fn} DM={dm0} W={w_ms} -> {r}")
        if r["verdict"] == "REAL_V2":
            real_pass += 1

    print("\n=== SELFTEST 3: 3 known RFIs (narrowband + zero-DM; must reject 3/3) ===")
    rfi_targets = [
        ("PM0133_00941", 51870.20894259, 1026.6, 122.0),
        ("PM0159_00191", 52861.14937963, 728.9, 99.0),
        ("PM0143_014B1", 52084.75904456, 335.0, 160.0),
    ]
    rfi_rej = 0
    for fn, mjd, dm0, w_ms in rfi_targets:
        path = cfg.resolve_fil_path(fn)
        s_c = int((mjd - meta[fn][0]) * 86400.0 / pipeline.TSAMP)
        r = verify_one_pulse(path, s_c, dm0, w_ms)
        print(f"  RFI  {fn} DM={dm0} W={w_ms} -> {r}")
        if r["verdict"] != "REAL_V2":
            rfi_rej += 1

    print(f"\nSELFTEST SUMMARY: INJ={inj_pass}/4  REAL={real_pass}/5  RFI_REJ={rfi_rej}/3")
    if inj_pass != 4 or real_pass != 5 or rfi_rej != 3:
        sys.exit(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--pool", default=f"{OUT_DIR}/pool_events.tsv")
    ap.add_argument("--out", default=f"{OUT_DIR}/verified_v2.tsv")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    if args.selftest:
        run_selftest()
        return

    meta = pipeline.load_meta(f"{BASE}/file_meta_all.txt")
    tasks = []
    with open(args.pool) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            fn = r["file"]
            if fn not in meta:
                continue
            tasks.append((
                fn, r["mjd"], float(r["dm"]), float(r["width_ms"]),
                float(r["snr"]), int(r["dm_hits"]), int(r["beam"]), int(r["n_beams"]),
                r["pool"], r["orig_status"], meta[fn][0],
            ))
    if args.limit > 0:
        tasks = tasks[:args.limit]

    print(f"[{time.strftime('%H:%M:%S')}] Starting verification of {len(tasks)} events with {args.workers} workers", flush=True)
    t0 = time.time()
    verdicts = Counter()
    real_rows = 0
    with open(args.out, "w") as out:
        out.write("file\tmjd\tdm_cand\twidth_ms\tsnr_tx\tdm_hits\tbeam\tn_beams\tpool\torig_status\tbest_dm\ts_best\ts_dm0\ts_neg\tmax_ch_frac\tn_sb_pos\tverdict\n")
        with Pool(args.workers) as pool:
            for i, res in enumerate(pool.imap_unordered(_worker, tasks, chunksize=16)):
                verdicts[res[-1]] += 1
                if res[-1] == "REAL_V2":
                    real_rows += 1
                out.write("\t".join(str(x) for x in res) + "\n")
                if (i + 1) % 20000 == 0:
                    print(f"[{time.strftime('%H:%M:%S')}] {i+1}/{len(tasks)} ({time.time()-t0:.0f}s) REAL_V2={real_rows}", flush=True)

    print(f"[{time.strftime('%H:%M:%S')}] Done in {time.time()-t0:.0f}s -> {args.out}", flush=True)
    print("Verdicts:", dict(verdicts))


if __name__ == "__main__":
    main()
