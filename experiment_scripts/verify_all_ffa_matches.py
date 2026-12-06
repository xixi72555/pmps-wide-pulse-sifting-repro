#!/usr/bin/env python3
"""Step 1: Raw-data re-verification of all 118 FFA pulsar matches in identity_v2.tsv."""
import csv
import json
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
from audit_stage1_pool import PARKES_ADJ  # noqa: E402

BASE = cfg.get_base_dir()
OUT_DIR = cfg.get_out_dir()
RFI_PERIODS_STRICT = [
    0.180, 0.250, 0.256, 0.500, 0.512, 1.000, 1.024, 1.500, 1.536, 1.5467,
    2.000, 2.048, 2.500, 2.560, 3.000, 3.072, 3.0934, 4.000, 4.096, 4.500,
    5.000, 5.120, 6.000, 7.500, 8.000, 8.192, 9.000, 10.000, 12.000, 15.000,
]
HARMONICS = (1.0, 2.0, 3.0, 0.5, 1.0 / 3.0)


def beam_char(b):
    return str(b) if b <= 9 else chr(ord("A") + b - 10)


def parse_fil_hdr(path):
    hdr = {}
    with open(path, "rb") as f:
        def rstr():
            n = struct.unpack("<i", f.read(4))[0]
            return f.read(n).decode("latin-1")
        assert rstr() == "HEADER_START"
        while True:
            k = rstr()
            if k == "HEADER_END":
                hdr["header_size"] = f.tell()
                break
            if k in ("rawdatafile", "source_name"):
                hdr[k] = rstr()
            elif k in ("az_start", "za_start", "src_raj", "src_dej", "tsamp", "fch1", "foff", "tstart", "period"):
                hdr[k] = struct.unpack("<d", f.read(8))[0]
            else:
                hdr[k] = struct.unpack("<i", f.read(4))[0]
    fsize = os.path.getsize(path)
    nch = hdr["nchans"]
    hdr["nsamp_raw"] = (fsize - hdr["header_size"]) * 8 // nch
    return hdr


def read_fil_ds(path, ds=4):
    """Read 1-bit filterbank, downsample by ds in time, mask dead channels, mean-subtract."""
    hdr = parse_fil_hdr(path)
    nch = hdr["nchans"]
    ts_ds = hdr["tsamp"] * ds
    ns_ds = hdr["nsamp_raw"] // ds
    arr = np.empty((ns_ds, nch), dtype=np.float32)
    chunk_ds = 65536
    bpr = nch // 8
    with open(path, "rb") as f:
        f.seek(hdr["header_size"])
        start = 0
        while start < ns_ds:
            nthis = min(ns_ds - start, chunk_ds)
            rd = f.read(nthis * ds * bpr)
            if not rd:
                break
            bits = np.unpackbits(np.frombuffer(rd, dtype=np.uint8), bitorder="little")
            m = len(bits) // (ds * nch)
            if m == 0:
                break
            blk = bits[:m * ds * nch].reshape(m, ds, nch).mean(axis=1)
            arr[start:start + m] = blk
            start += m
    arr = arr[:start]
    stds = arr.std(axis=0)
    good = stds > 1e-4
    arr = arr[:, good]
    arr -= arr.mean(axis=0, keepdims=True)
    freqs = (hdr["fch1"] + np.arange(nch) * hdr["foff"])[good]
    return hdr, ts_ds, freqs, arr


def dedisperse_arr(arr, freqs, ts_ds, dm):
    if dm == 0.0:
        return arr.sum(axis=1)
    delays = np.round(pipeline.K * dm * (freqs**-2 - freqs[0]**-2) / ts_ds).astype(int)
    out = np.zeros(arr.shape[0], dtype=np.float32)
    for c in range(arr.shape[1]):
        out += np.roll(arr[:, c], -delays[c])
    return out


def riptide_peak(ts_arr, tsamp, p_center, rel_half=0.0015):
    """Run narrow FFA around p_center; return (p_best, snr_best)."""
    from riptide import TimeSeries
    from riptide.search import ffa_search
    lo = max(p_center * (1.0 - rel_half), tsamp * 64)
    hi = p_center * (1.0 + rel_half)
    if hi <= lo * 1.0001:
        hi = lo * 1.0005
    ts = TimeSeries.from_numpy_array(ts_arr.astype(np.float32), tsamp)
    _, pg = ffa_search(
        ts, period_min=lo, period_max=hi,
        fpmin=4, bins_min=64, bins_max=96, ducy_max=0.25, wtsp=1.3,
    )
    snrs = np.asarray(pg.snrs)
    if snrs.size == 0:
        return p_center, 0.0
    i, j = np.unravel_index(np.argmax(snrs), snrs.shape)
    return float(pg.periods[i]), float(snrs[i, j])


def fold_profile_snr(ts_arr, tsamp, P_s, nbins=64):
    """Direct phase fold with multi-width boxcar over off-pulse MAD."""
    idx = np.floor(((np.arange(len(ts_arr)) * tsamp) % P_s) / P_s * nbins).astype(np.int32) % nbins
    prof = np.bincount(idx, weights=ts_arr, minlength=nbins)
    cnt = np.bincount(idx, minlength=nbins)
    prof = prof / np.maximum(cnt, 1)
    med = np.median(prof)
    mad = np.median(np.abs(prof - med)) * 1.4826
    if mad <= 1e-12:
        return 0.0, 0.0
    best = 0.0
    best_ph = 0.0
    dprof = prof - med
    ext = np.concatenate([dprof, dprof])
    for w in (1, 2, 4, 6, 8, 12, 16):
        sm = np.convolve(ext, np.ones(w), mode="valid")[:nbins]
        s = float(np.max(sm) / (mad * np.sqrt(w)))
        if s > best:
            best = s
            best_ph = float(np.argmax(sm)) / nbins
    return best, best_ph


def is_rfi_period_strict(p_s):
    for rp in RFI_PERIODS_STRICT:
        if abs(p_s - rp) / rp < 0.005:
            return rp
    return 0.0


def verify_one(args):
    row, in_ukp = args
    fn = row["file"]
    path = cfg.resolve_fil_path(fn)
    if not os.path.exists(path):
        return {**row, "status_reaudit": "MISSING_FIL"}

    dm_obs = float(row["dm"])
    p_det_s = float(row["period_s"])
    psr_name = row["matched_psr"]
    p_cat_ms = float(row["psr_period_ms"]) if row["psr_period_ms"] not in ("", "nan", "None") else -1.0
    dm_cat = float(row["psr_dm"]) if row["psr_dm"] not in ("", "nan", "None") else -1.0
    dist_deg = float(row["dist_deg"]) if row["dist_deg"] not in ("", "nan", "None") else -1.0
    valid_cat_p = (0.0 < p_cat_ms < 50000.0)

    # Choose ds: 4 (1ms) for P>=0.15s, else 1 (0.25ms)
    min_p = p_det_s
    if valid_cat_p:
        min_p = min(min_p, p_cat_ms / 1000.0)
    ds = 4 if min_p >= 0.15 else 1

    hdr, ts_ds, freqs, arr = read_fil_ds(path, ds=ds)
    ts0 = dedisperse_arr(arr, freqs, ts_ds, 0.0)
    ts_obs = dedisperse_arr(arr, freqs, ts_ds, dm_obs)

    # Exact peak around p_det_s at DM=DM_obs, and fold DM=0 at that exact period (plus narrow riptide check)
    p_obs_exact, snr_dm_obs = riptide_peak(ts_obs, ts_ds, p_det_s, rel_half=0.001)
    snr_dm0_exact, _ = fold_profile_snr(ts0, ts_ds, p_obs_exact)
    _, snr_dm0_rip = riptide_peak(ts0, ts_ds, p_obs_exact, rel_half=0.0005)
    snr_dm0 = max(snr_dm0_exact, snr_dm0_rip)

    # Check DM=DM_cat and P=P_cat (±0.15%)
    p_cat_s = p_cat_ms / 1000.0 if valid_cat_p else -1.0
    if valid_cat_p and dm_cat >= 0:
        ts_cat = ts_obs if abs(dm_cat - dm_obs) < 1.0 else dedisperse_arr(arr, freqs, ts_ds, dm_cat)
        p_best_cat, snr_dm_cat = riptide_peak(ts_cat, ts_ds, p_cat_s, rel_half=0.0015)
        snr_cat_dm0_f, _ = fold_profile_snr(ts0, ts_ds, p_best_cat)
        _, snr_cat_dm0_r = riptide_peak(ts0, ts_ds, p_best_cat, rel_half=0.0005)
        snr_cat_dm0 = max(snr_cat_dm0_f, snr_cat_dm0_r)
    elif valid_cat_p:
        p_best_cat, snr_dm_cat = riptide_peak(ts_obs, ts_ds, p_cat_s, rel_half=0.0015)
        snr_cat_dm0, _ = fold_profile_snr(ts0, ts_ds, p_best_cat)
    else:
        p_best_cat, snr_dm_cat, snr_cat_dm0 = -1.0, 0.0, 0.0

    # Harmonic relation between p_obs_exact and p_cat_s
    p_rel_best = 999.0
    best_harm = 0.0
    if valid_cat_p:
        for h in HARMONICS:
            exp_p = p_cat_s * h
            rel = abs(p_obs_exact - exp_p) / exp_p
            if rel < p_rel_best:
                p_rel_best = rel
                best_harm = h

    p_cat_rel = abs(p_best_cat - p_cat_s) / p_cat_s if (valid_cat_p and p_best_cat > 0) else 999.0

    # Check 3 non-adjacent sibling beams at (p_obs_exact, DM=0) & (p_obs_exact, DM=dm_obs)
    pt = pipeline.pointing_of(fn)
    b = pipeline.beam_of(fn)
    excl = {b} | PARKES_ADJ.get(b, set())
    sib_dm0 = []
    sib_dmobs = []
    sib_beams = []
    for ob in range(13, 0, -1):
        if ob in excl:
            continue
        ob_fn = f"{pt}{beam_char(ob)}1"
        ob_path = cfg.resolve_fil_path(ob_fn)
        if not os.path.exists(ob_path):
            continue
        _, ts_ds2, fr2, a2 = read_fil_ds(ob_path, ds=ds)
        s0_arr = dedisperse_arr(a2, fr2, ts_ds2, 0.0)
        sobs_arr = dedisperse_arr(a2, fr2, ts_ds2, dm_obs)
        f0, _ = fold_profile_snr(s0_arr, ts_ds2, p_obs_exact)
        _, r0 = riptide_peak(s0_arr, ts_ds2, p_obs_exact, rel_half=0.0005)
        fobs, _ = fold_profile_snr(sobs_arr, ts_ds2, p_obs_exact)
        _, robs = riptide_peak(sobs_arr, ts_ds2, p_obs_exact, rel_half=0.0005)
        sib_dm0.append(max(f0, r0))
        sib_dmobs.append(max(fobs, robs))
        sib_beams.append(beam_char(ob))
        if len(sib_beams) >= 3:
            break

    max_sib_dm0 = max(sib_dm0) if sib_dm0 else 0.0
    max_sib_dmobs = max(sib_dmobs) if sib_dmobs else 0.0
    n_sib_ge6_dm0 = sum(x >= 6.0 for x in sib_dm0)
    n_sib_ge6_dmobs = sum(x >= 6.0 for x in sib_dmobs)

    dm_diff = abs(dm_obs - dm_cat) if dm_cat >= 0 else -1.0
    dm_tol = max(100.0, 0.35 * dm_cat) if dm_cat >= 0 else 9999.0

    # Strict confirmation rule
    cat_direct_ok = (
        valid_cat_p
        and p_cat_rel <= 0.0015
        and snr_dm_cat >= 9.0
        and (snr_dm_cat > 1.15 * snr_cat_dm0 or (0 <= dm_cat < 35))
    )
    obs_match_ok = (
        valid_cat_p
        and p_rel_best <= 0.0015
        and snr_dm_obs >= 9.0
        and (snr_dm_obs > 1.15 * snr_dm0 or dm_obs < 35)
        and (dm_cat < 0 or dm_diff <= dm_tol)
    )
    not_multibeam_rfi = (
        (n_sib_ge6_dm0 == 0 and n_sib_ge6_dmobs == 0)
        or (
            p_rel_best <= 0.0006
            and snr_dm_obs > 1.2 * snr_dm0
            and snr_dm_obs > 3.0 * max(max_sib_dm0, max_sib_dmobs)
        )
    )

    rfi_hit = is_rfi_period_strict(p_obs_exact)

    if (cat_direct_ok or obs_match_ok) and not_multibeam_rfi and (dist_deg <= 0.45 or cat_direct_ok):
        status = "CONFIRMED_KNOWN"
    elif (n_sib_ge6_dm0 >= 1 or n_sib_ge6_dmobs >= 1 or snr_dm0 >= snr_dm_obs * 0.95 or rfi_hit > 0) and (
        not cat_direct_ok
    ):
        status = "RFI_FALSE_MATCH"
    elif max(snr_dm_obs, snr_dm_cat) < 9.0:
        status = "NOISE_OR_WEAK_MATCH"
    else:
        status = "NEEDS_MANUAL_INSPECT"

    return {
        "file": fn,
        "matched_psr": psr_name,
        "method": row["method"],
        "in_ukp": str(int(in_ukp)),
        "dm_obs": f"{dm_obs:.2f}",
        "dm_cat": f"{dm_cat:.2f}",
        "p_obs_s": f"{p_obs_exact:.6f}",
        "p_cat_s": f"{p_cat_s:.6f}" if valid_cat_p else "-1",
        "p_rel_best": f"{p_rel_best:.6f}",
        "best_harm": f"{best_harm:.2f}",
        "dist_deg": f"{dist_deg:.3f}",
        "snr_tab": row["snr"],
        "snr_dm0": f"{snr_dm0:.1f}",
        "snr_dm_obs": f"{snr_dm_obs:.1f}",
        "p_best_cat_s": f"{p_best_cat:.6f}",
        "p_cat_rel": f"{p_cat_rel:.6f}",
        "snr_dm_cat": f"{snr_dm_cat:.1f}",
        "snr_cat_dm0": f"{snr_cat_dm0:.1f}",
        "sib_beams": ",".join(sib_beams),
        "max_sib_dm0": f"{max_sib_dm0:.1f}",
        "max_sib_dmobs": f"{max_sib_dmobs:.1f}",
        "n_sib_ge6_dm0": str(n_sib_ge6_dm0),
        "n_sib_ge6_dmobs": str(n_sib_ge6_dmobs),
        "rfi_period_hit": f"{rfi_hit:.4f}",
        "status_reaudit": status,
    }


def main():
    t0 = time.time()
    out_dir = cfg.get_out_dir()
    os.makedirs(out_dir, exist_ok=True)
    ukp_path = os.path.join(cfg.MANIFESTS_DIR, "unified_known_pulsars.tsv")
    if not os.path.exists(ukp_path):
        ukp_path = os.path.join(out_dir, "unified_known_pulsars.tsv")
    ukp_files = (
        {r["file"] for r in csv.DictReader(open(ukp_path), delimiter="\t")}
        if os.path.exists(ukp_path)
        else set()
    )
    rows = [
        r
        for r in csv.DictReader(open(os.path.join(out_dir, "identity_v2.tsv")), delimiter="\t")
        if r["matched_psr"].strip() and r["matched_psr"].strip() != "UNMATCHED"
    ]
    print(f"Loaded {len(rows)} matched beams from identity_v2.tsv", flush=True)
    tasks = [(r, r["file"] in ukp_files) for r in rows]

    with Pool(16) as pool:
        results = list(pool.imap_unordered(verify_one, tasks, chunksize=2))

    # Preserve input order
    by_file = {r["file"]: r for r in results}
    ordered = [by_file[r["file"]] for r in rows]

    out_path = f"{OUT_DIR}/ffa_match_reaudit.tsv"
    cols = list(ordered[0].keys())
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t")
        w.writeheader()
        w.writerows(ordered)

    counts = Counter(r["status_reaudit"] for r in ordered)
    ukp_counts = Counter(r["status_reaudit"] for r in ordered if r["in_ukp"] == "1")
    print(f"Done in {time.time() - t0:.1f}s -> {out_path}")
    print("All 118 status counts:", dict(counts))
    print("In unified_known_pulsars (108) status counts:", dict(ukp_counts))
    print("\n--- Non-CONFIRMED rows ---")
    for r in ordered:
        if r["status_reaudit"] != "CONFIRMED_KNOWN":
            print(
                f"  {r['file']:12s} | ukp={r['in_ukp']} | {r['status_reaudit']:18s} | {r['matched_psr']:14s} | "
                f"DM:{r['dm_obs']}/{r['dm_cat']} | P:{r['p_obs_s']}/{r['p_cat_s']}(rel={r['p_rel_best']}) | "
                f"S0={r['snr_dm0']} Sobs={r['snr_dm_obs']} Scat={r['snr_dm_cat']}(d0={r['snr_cat_dm0']}) | "
                f"sib0={r['max_sib_dm0']} sibD={r['max_sib_dmobs']}"
            )


if __name__ == "__main__":
    main()
