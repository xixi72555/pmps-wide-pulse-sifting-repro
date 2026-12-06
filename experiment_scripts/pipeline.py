#!/usr/bin/env python3
"""Unified wide-pulse (50-500 ms) pipeline for the Parkes multibeam survey.

One command runs the whole chain:
  index -> RFI vet -> PTD match -> DM verify -> CGCA -> FFA -> summary -> collect

Examples:
  python3 pipeline.py index analyze match dm cgca ffa summary collect \
      --cands-dir <cands_dir> \
      --prefix all
  python3 pipeline.py dm --prefix all --limit 500   # resume / test a stage

Fixes vs the old per-stage scripts:
  * MJD written with full precision (%.8f) everywhere
  * stage outputs are parameterised (--prefix), no more copy-paste scripts
  * CGCA no longer skips PTD-known files by default (--cgca-skip-ptd to opt in)
  * FFA tolerance configurable (--ffa-ddm, --ffa-dist)
"""
import argparse, csv, glob, os, re, shutil, sqlite3, struct, subprocess, sys, time
from collections import defaultdict
from multiprocessing import Pool
from multiprocessing.pool import ThreadPool
import http.cookiejar, urllib.request, urllib.parse

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
import repro_config as cfg
import numpy as np

BASE = cfg.get_base_dir()
PTD_DB = os.environ.get("PMPS_PTD_DB", os.path.join(cfg.get_data_root(), "Pulsar_fits_database_v1.db"))
DEFAULT_META = os.environ.get("PMPS_FILE_META", os.path.join(cfg.get_data_root(), "file_meta_all.txt"))
WMIN, WMAX = 50.0, 500.0
K = 4148.8064239
FREQ = np.array([1516.5 + i * (-3.0) for i in range(96)])
TSAMP = 0.00025


def ts():
    return time.strftime("%H:%M:%S")


# ---------------- common helpers ----------------

def load_meta(path):
    meta = {}
    with open(path) as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["tstart"] != "None":
                meta[row["file"]] = (float(row["tstart"]), row.get("ra", ""), row.get("dec", ""))
    return meta


def beam_of(stem):
    b = stem[-2]
    return int(b) if b.isdigit() else ord(b.upper()) - ord("A") + 10


def pointing_of(stem):
    return stem[:-2]


def psr_files_set():
    con = sqlite3.connect(PTD_DB)
    cur = con.cursor()
    psr = set()
    cur.execute("SELECT filename FROM file")
    for (fn,) in cur.fetchall():
        psr.add(os.path.basename(fn).replace(".sf", "").replace(".fil", ""))
    con.close()
    return psr


def parse_hdr(raw):
    text = raw.decode("latin-1", "replace")
    m = re.search(r"(\d{5})\s+(\d{2}:\d{2}:\d{2}\.\d{4})", text)
    mjd = None
    if m:
        hh, mm, ss = m.group(2).split(":")
        mjd = float(m.group(1)) + (int(hh) * 3600 + int(mm) * 60 + float(ss)) / 86400.0
    m2 = re.search(r"(\d{2}:\d{2}:\d{2}\.\d{4})\s+([+-]?\d{2}:\d{2}:\d{2}\.\d{3})", text)
    ra = m2.group(1) if m2 else None
    dec = m2.group(2) if m2 else None
    m3 = re.search(r"G\d+", text)
    return mjd, ra, dec, (m3.group(0) if m3 else None)


# ---------------- stage: index ----------------

def stage_index(cands_dir, meta_path, out_path):
    meta = load_meta(meta_path)
    nfiles = ncand = 0
    with open(out_path, "w") as out:
        out.write("file\tmjd\tdm\twidth_ms\tsnr\tpng\n")
        for candfile in sorted(glob.glob(os.path.join(cands_dir, "*.cands"))):
            stem = os.path.basename(candfile).replace(".cands", "")
            parts = stem.split("_")
            if len(parts) < 3:
                continue
            filestem = "_".join(parts[:2])
            nfiles += 1
            try:
                hdr_tstart = float(parts[2])
            except (IndexError, ValueError):
                hdr_tstart = 50591.561840277776
            offset = meta.get(filestem, (hdr_tstart, "", ""))[0] - hdr_tstart
            with open(candfile) as fh:
                for line in fh:
                    p = line.split()
                    if len(p) < 6:
                        continue
                    try:
                        mjd = float(p[2]) + offset
                        dm = float(p[3]); width = float(p[4]); snr = float(p[5])
                    except ValueError:
                        continue
                    if WMIN <= width <= WMAX:
                        png = p[8] if len(p) > 8 else ""
                        out.write(f"{filestem}\t{mjd:.10f}\t{dm:.3f}\t{width:.3f}\t{snr:.3f}\t{png}\n")
                        ncand += 1
    print(f"[{ts()}] index: files={nfiles} candidates(50-500ms)={ncand} -> {out_path}", flush=True)


# ---------------- stage: analyze (RFI vet) ----------------

def stage_analyze(index_path, events_path, survivors_path, cluster_tol=1.0, dm_hits_rfi=5):
    rows = []
    for row in csv.DictReader(open(index_path), delimiter="\t"):
        rows.append((row["file"], float(row["mjd"]), float(row["dm"]),
                     float(row["width_ms"]), float(row["snr"]), row["png"]))
    byfile = defaultdict(list)
    for r in rows:
        byfile[r[0]].append(r)

    events_all = []
    for filestem, cands in sorted(byfile.items()):
        cands.sort(key=lambda x: x[1])
        clusters, cur = [], [cands[0]]
        for c in cands[1:]:
            if c[1] - cur[-1][1] <= cluster_tol / 86400.0:
                cur.append(c)
            else:
                clusters.append(cur)
                cur = [c]
        clusters.append(cur)
        for cl in clusters:
            best = max(cl, key=lambda x: x[4])
            dms = sorted(set(round(c[2], 1) for c in cl))
            events_all.append({
                "file": filestem, "mjd": best[1], "dm": best[2], "width": best[3],
                "snr": best[4], "png": best[5], "dm_hits": len(dms),
                "beam": beam_of(filestem), "pointing": pointing_of(filestem), "ncand": len(cl),
            })

    by_pt_time = defaultdict(list)
    for ev in events_all:
        by_pt_time[(ev["pointing"], round(ev["mjd"], 5))].append(ev)
    multibeam = {k for k, v in by_pt_time.items() if len({e["beam"] for e in v}) > 1}

    survivors = []
    for ev in events_all:
        flags = []
        if ev["dm"] < 10:
            flags.append("lowDM")
        if ev["dm_hits"] >= dm_hits_rfi:
            flags.append("manyDM")
        if (ev["pointing"], round(ev["mjd"], 5)) in multibeam:
            flags.append("multibeam")
        ev["flags"] = flags
        if not flags:
            survivors.append(ev)

    with open(events_path, "w") as f:
        f.write("file\tmjd\tdm\twidth_ms\tsnr\tdm_hits\tbeam\tflags\tpng\n")
        for ev in sorted(events_all, key=lambda e: (e["file"], e["mjd"])):
            f.write("\t".join([ev["file"], f"{ev['mjd']:.8f}", f"{ev['dm']:.1f}",
                               f"{ev['width']:.1f}", f"{ev['snr']:.1f}",
                               str(ev["dm_hits"]), str(ev["beam"]),
                               ",".join(ev["flags"]), ev["png"]]) + "\n")
    with open(survivors_path, "w") as f:
        f.write("file\tmjd\tdm\twidth_ms\tsnr\tdm_hits\tbeam\tpng\n")
        for ev in sorted(survivors, key=lambda e: (-e["snr"], e["file"])):
            f.write("\t".join([ev["file"], f"{ev['mjd']:.8f}", f"{ev['dm']:.1f}",
                               f"{ev['width']:.1f}", f"{ev['snr']:.1f}",
                               str(ev["dm_hits"]), str(ev["beam"]), ev["png"]]) + "\n")
    print(f"[{ts()}] analyze: events={len(events_all)} survivors={len(survivors)}", flush=True)


# ---------------- stage: PTD match ----------------

def stage_match(survivors_path, matched_path):
    con = sqlite3.connect(PTD_DB)
    cur = con.cursor()
    cur.execute("""
        SELECT f.filename, f.timeStartMJD, p.jname, p.dm,
               s.timeBegin, s.timeEnd, s.snr_max
        FROM fileSegment s JOIN file f ON s.pfLinkID=f.pfLinkID
        JOIN pulsar p ON f.pulsarID=p.pulsarID
    """)
    segs = [(os.path.basename(fn).replace(".sf", ""), tst, jn, pdm, tb, te, snr)
            for fn, tst, jn, pdm, tb, te, snr in cur.fetchall()]
    con.close()
    byfile = defaultdict(list)
    for s in segs:
        byfile[s[0]].append(s)

    rows = list(csv.DictReader(open(survivors_path), delimiter="\t"))
    matched = 0
    with open(matched_path, "w") as out:
        out.write("file\tmjd\tdm\twidth_ms\tsnr\tbeam\tmatched_pulsar\tptd2_dm\tdt_s\n")
        for r in rows:
            f = r["file"]; mjd = float(r["mjd"]); dm = float(r["dm"])
            best = None
            for s in byfile.get(f, []):
                key, tst, jn, pdm, tb, te, snr = s
                if tst is None:
                    continue
                t_rel = (mjd - tst) * 86400.0
                if tb - 2.5 <= t_rel <= te + 2.5 and abs(dm - pdm) <= 25:
                    dt = min(abs(t_rel - tb), abs(t_rel - te))
                    if best is None or dt < best[0]:
                        best = (dt, jn, pdm)
            if best:
                matched += 1
                out.write("\t".join([f, r["mjd"], r["dm"], r["width_ms"], r["snr"], r["beam"],
                                     best[1], f"{best[2]:.1f}", f"{best[0]:.3f}"]) + "\n")
            else:
                out.write("\t".join([f, r["mjd"], r["dm"], r["width_ms"], r["snr"], r["beam"],
                                     "UNKNOWN", "", ""]) + "\n")
    print(f"[{ts()}] match: survivors={len(rows)} matched_known={matched} unknown={len(rows)-matched}", flush=True)


# ---------------- stage: DM verification ----------------

def read_window(path, s_center, nwin):
    with open(path, "rb") as f:
        raw = f.read(600); pos = 0
        while True:
            n = struct.unpack("I", raw[pos:pos+4])[0]
            nm = raw[pos+4:pos+4+n].decode("latin-1"); pos += 4 + n
            if nm == "HEADER_START":
                continue
            if nm == "HEADER_END":
                break
            if nm in ("rawdatafile", "source_name"):
                sl = struct.unpack("I", raw[pos:pos+4])[0]; pos += 4 + sl
            elif nm in ("az_start", "za_start", "src_raj", "src_dej", "tsamp", "fch1", "foff", "tstart", "period"):
                pos += 8
            else:
                pos += 4
        hs = pos
        s0 = max(s_center - nwin // 2, 0)
        f.seek(hs + s0 * 96 // 8)
        rd = f.read(nwin * 96 // 8)
    bits = np.unpackbits(np.frombuffer(rd, dtype=np.uint8), bitorder="little").astype(np.float32)
    return bits[:nwin*96].reshape(nwin, 96).T, s0


def boxcar_snr(prof, width_samp):
    kernel = np.ones(width_samp) / width_samp
    smooth = np.convolve(prof, kernel, mode="same")
    m, s = np.mean(smooth), np.std(smooth)
    if s == 0:
        return 0.0
    return (np.max(smooth) - m) / s


def _dm_verify_one(arg):
    f, mjd, dm0, w_ms, tstart = arg
    path = cfg.resolve_fil_path(f)
    if not os.path.exists(path):
        return (f, mjd, dm0, -1, -1, -1, "nofile")
    s_center = int((mjd - tstart) * 86400.0 / TSAMP)
    nwin = int(4.0 / TSAMP)
    try:
        data, s0 = read_window(path, s_center, nwin)
    except Exception as e:
        return (f, mjd, dm0, -1, -1, -1, "readerr:" + str(e)[:30])
    if data.size == 0:
        return (f, mjd, dm0, -1, -1, -1, "empty")
    w_samp = max(int(w_ms / 0.25), 1)
    dmax = min(dm0 * 2.5, 1000.0)
    dms = np.concatenate([[0, 10], np.arange(20, max(dmax, 200), 15)])
    snrs = []
    for dm in dms:
        delays = np.round(K * dm * (1.0 / FREQ**2 - 1.0 / FREQ[0]**2) / TSAMP).astype(int)
        dd = np.empty_like(data)
        for i, d in enumerate(delays):
            dd[i] = np.roll(data[i], -d)
        prof = dd.sum(axis=0)
        snrs.append(boxcar_snr(prof, w_samp))
    snrs = np.array(snrs)
    best = dms[np.argmax(snrs)]
    s0_dm = snrs[0]
    s_best = snrs.max()
    if s_best > s0_dm * 1.8 and abs(best - dm0) < dm0 * 0.35:
        verdict = "REAL"
    elif s0_dm > 0.8 * s_best:
        verdict = "RFI"
    else:
        verdict = "WEAK"
    return (f, mjd, dm0, best, s_best, s0_dm, verdict)


def stage_dm(survivors_path, matched_path, meta_path, out_path, workers=8, limit=0):
    meta = load_meta(meta_path)
    matched = set()
    for row in csv.DictReader(open(matched_path), delimiter="\t"):
        if row["matched_pulsar"] not in ("", "UNKNOWN"):
            matched.add((row["file"], row["mjd"]))
    tasks = []
    for r in csv.DictReader(open(survivors_path), delimiter="\t"):
        if (r["file"], r["mjd"]) in matched:
            continue
        if r["file"] not in meta:
            continue
        tasks.append((r["file"], float(r["mjd"]), float(r["dm"]), float(r["width_ms"]), meta[r["file"]][0]))
    if limit > 0:
        tasks = tasks[:limit]
    print(f"[{ts()}] dm: verify tasks={len(tasks)}", flush=True)
    with open(out_path, "w") as out:
        out.write("file\tmjd\tdm_cand\tbest_dm\tsnr_best\tsnr_dm0\tverdict\n")
        with Pool(workers) as p:
            for i, res in enumerate(p.imap_unordered(_dm_verify_one, tasks, chunksize=8)):
                f, mjd, dm0, best, s_best, s0_dm, verdict = res
                out.write(f"{f}\t{mjd:.8f}\t{dm0:.1f}\t{best}\t{s_best}\t{s0_dm}\t{verdict}\n")
                if i % 500 == 0:
                    print(f"[{ts()}] dm: {i+1}/{len(tasks)}", flush=True)
    print(f"[{ts()}] dm done -> {out_path}", flush=True)


# ---------------- stage: CGCA ----------------

def _cgca_query(opener, csrf, ra_dec, dm, dmtol):
    data = {"csrf_token": csrf, "coordinates": ra_dec, "lb_or_radec": "y",
            "radius": "1.0", "dm": str(dm) if dm is not None else "",
            "dmtol": str(dmtol), "search": "Search"}
    req = urllib.request.Request(CGCA_URL, data=urllib.parse.urlencode(data).encode())
    r = opener.open(req, timeout=60)
    html = r.read().decode("utf-8", "replace")
    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", html, re.S)
    out = []
    for row in rows:
        cells = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, re.S)
        cells = [re.sub(r"<[^>]+>", "", c).strip() for c in cells]
        if len(cells) >= 8 and cells[1] and cells[1] != "PSR":
            out.append(cells)
    return out


def _cgca_one(arg):
    import http.cookiejar, urllib.request, urllib.parse
    file, mjd, dm, ra, dec = arg
    coord = "%s %s" % (ra, dec)
    for attempt in range(3):
        try:
            cj = http.cookiejar.CookieJar()
            opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))
            r = opener.open(CGCA_URL, timeout=30)
            html = r.read().decode("utf-8", "replace")
            m = re.search(r'name="csrf_token" type="hidden" value="([^"]+)"', html)
            csrf = m.group(1) if m else None
            if not csrf:
                return (file, mjd, dm, ra, dec, [("ERR", "no csrf")])
            res = _cgca_query(opener, csrf, coord, dm, 50.0)
            return (file, mjd, dm, ra, dec, res)
        except Exception as e:
            if attempt == 2:
                return (file, mjd, dm, ra, dec, [("ERR", str(e)[:40])])
            time.sleep(2)
    return (file, mjd, dm, ra, dec, [])


def stage_cgca(verified_path, meta_path, out_path, skip_ptd=False, threads=3):
    import http.cookiejar, urllib.request, urllib.parse
    meta = load_meta(meta_path)
    psr_files = psr_files_set() if skip_ptd else set()
    # resume: skip candidates already present in the output file
    done = set()
    if os.path.exists(out_path):
        for row in csv.DictReader(open(out_path), delimiter="\t"):
            if row["psr"] not in ("", "ERR"):
                done.add((row["file"], row["mjd"]))
    tasks = []
    for r in csv.DictReader(open(verified_path), delimiter="\t"):
        if r["verdict"] != "REAL" or r["file"] in psr_files:
            continue
        if r["file"] not in meta:
            continue
        if (r["file"], r["mjd"]) in done:
            continue
        ra, dec = meta[r["file"]][1], meta[r["file"]][2]
        tasks.append((r["file"], r["mjd"], float(r["dm_cand"]), ra, dec))
    first = not os.path.exists(out_path)
    print(f"[{ts()}] cgca: cached={len(done)} new tasks={len(tasks)}", flush=True)
    with open(out_path, "a" if not first else "w") as out:
        if first:
            out.write("file\tmjd\tdm_cand\tra\tdec\tpsr\tpsr_dm\tperiod_ms\tsurvey\tdist_deg\n")
        with ThreadPool(threads) as pool:
            for res in pool.imap_unordered(_cgca_one, tasks, chunksize=1):
                file, mjd, dm, ra, dec, hits = res
                if hits and hits[0][0] != "ERR":
                    for h in hits:
                        out.write("\t".join([file, mjd, "%.1f" % dm, ra, dec,
                                             h[1], h[5], h[4], h[6], h[8]]) + "\n")
                elif hits and hits[0][0] == "ERR":
                    out.write("\t".join([file, mjd, "%.1f" % dm, ra, dec, "ERR", "", "", hits[0][1], ""]) + "\n")
    print(f"[{ts()}] cgca done -> {out_path}", flush=True)


# ---------------- stage: FFA ----------------

def dedisperse_ts(path, dm):
    with open(path, "rb") as f:
        raw = f.read(4096); pos = 0
        hdr = {}
        while True:
            n = struct.unpack("I", raw[pos:pos+4])[0]
            nm = raw[pos+4:pos+4+n].decode("latin-1"); pos += 4 + n
            if nm == "HEADER_START":
                continue
            if nm == "HEADER_END":
                break
            if nm in ("rawdatafile", "source_name"):
                sl = struct.unpack("I", raw[pos:pos+4])[0]; pos += 4
                hdr[nm] = raw[pos:pos+sl].decode("latin-1"); pos += sl
            elif nm in ("az_start", "za_start", "src_raj", "src_dej", "tsamp", "fch1", "foff", "tstart", "period"):
                hdr[nm] = struct.unpack("d", raw[pos:pos+8])[0]; pos += 8
            else:
                hdr[nm] = struct.unpack("I", raw[pos:pos+4])[0]; pos += 4
        hs = pos
        f.seek(0, 2); fsize = f.tell()
    tsamp = hdr["tsamp"]; nchans = hdr["nchans"]; fch1 = hdr["fch1"]; foff = hdr["foff"]
    nsamp = (fsize - hs) * 8 // nchans
    freqs = np.array([fch1 + i * foff for i in range(nchans)])
    delays = np.round(K * dm * (1.0 / freqs**2 - 1.0 / freqs[0]**2) / tsamp).astype(int)
    prof = np.zeros(nsamp, dtype=np.float32)
    CHUNK = 2_000_000
    with open(path, "rb") as f:
        f.seek(hs); start = 0
        while start < nsamp:
            rd = f.read(min(((nsamp - start) * nchans + 7) // 8, CHUNK * nchans // 8))
            bits = np.unpackbits(np.frombuffer(rd, dtype=np.uint8), bitorder="little").astype(np.float32)
            nthis = len(bits) // nchans
            blk = bits[:nthis*nchans].reshape(nthis, nchans)
            dd = np.empty_like(blk)
            for c in range(nchans):
                dd[:, c] = np.roll(blk[:, c], -delays[c])
            prof[start:start+nthis] = dd.sum(axis=1)
            start += nthis
            if nthis == 0:
                break
    return prof, tsamp


def _ffa_one(arg):
    file, dm, P_s, psr = arg
    try:
        path = cfg.resolve_fil_path(file)
        prof, tsamp = dedisperse_ts(path, dm)
        from riptide import TimeSeries
        from riptide.search import ffa_search
        ts = TimeSeries.from_numpy_array(prof, tsamp)
        lo = max(P_s * 0.97, tsamp * 4)
        hi = P_s * 1.03
        t2, pg = ffa_search(ts, period_min=lo, period_max=hi, fpmin=4,
                            bins_min=64, bins_max=96, ducy_max=0.25, wtsp=1.3)
        i, j = np.unravel_index(np.argmax(pg.snrs), pg.snrs.shape)
        bestP = float(pg.periods[i]); snr = float(pg.snrs[i, j])
        dev = abs(bestP - P_s) / P_s * 100.0
        v = "MATCH" if (snr >= 6 and dev < 3.0) else ("NEAR" if snr >= 4 else "NO")
        return (file, dm, P_s * 1000, psr, bestP * 1000, snr, dev, v)
    except Exception as e:
        return (file, dm, P_s * 1000, psr, -1, -1, -1, "ERR:" + str(e)[:30])


def stage_ffa(cgca_path, out_path, ddm_tol=15.0, dist_tol=1.0, workers=4):
    rows = list(csv.DictReader(open(cgca_path), delimiter="\t"))
    tasks = {}
    for r in rows:
        try:
            ddm = abs(float(r["dm_cand"]) - float(r["psr_dm"]))
            dist = float(r["dist_deg"])
            P = float(r["period_ms"])
        except Exception:
            continue
        if ddm < ddm_tol and dist < dist_tol and P > 10:
            key = (r["file"], r["psr"])
            if key not in tasks:
                tasks[key] = (r["file"], float(r["dm_cand"]), P / 1000.0, r["psr"])
    print(f"[{ts()}] ffa: unique tasks={len(tasks)}", flush=True)
    with open(out_path, "w") as out:
        out.write("file\tdm\tdm_cand\tpsr\tPcat_ms\tPbest_ms\tsnr\tdev_pct\tverdict\n")
        with Pool(workers) as p:
            for res in p.imap_unordered(_ffa_one, list(tasks.values()), chunksize=1):
                file, dm, Pc, psr, Pb, snr, dev, v = res
                out.write("\t".join([file, "%.1f" % dm, "%.1f" % dm, psr, "%.3f" % Pc,
                                     "%.3f" % Pb if Pb > 0 else "nan",
                                     "%.1f" % snr if snr > 0 else "nan",
                                     "%.2f" % dev if dev > 0 else "nan", v]) + "\n")
    print(f"[{ts()}] ffa done -> {out_path}", flush=True)


# ---------------- stage: summary ----------------

def load_identity(path):
    """file -> (psr, period_ms, dist_deg, snr) from the blind period-search identification.

    These are directions whose candidate DM disagreed with the catalog DM (so the old
    DM-tolerance test rejected them) but whose *period* matches a catalog pulsar.
    """
    ident = {}
    if not path or not os.path.exists(path):
        return ident
    for r in csv.DictReader(open(path), delimiter="\t"):
        psr = r.get("matched_psr", "")
        if not psr or psr == "UNMATCHED" or psr.startswith(("FFA_ERR", "MISSING")):
            continue
        try:
            snr = float(r["snr"])
        except (TypeError, ValueError):
            snr = 0.0
        prev = ident.get(r["file"])
        if prev is None or snr > prev[3]:
            ident[r["file"]] = (psr, r.get("psr_period_ms", ""), r.get("dist_deg", ""), snr)
    return ident


def stage_summary(matched_path, cgca_paths, ffa_path, verified_path, survivors_path, out_path,
                  identity_path=None):
    ident = load_identity(identity_path)
    if ident:
        print(f"[{ts()}] summary: period-identity table loaded ({len(ident)} directions)", flush=True)
    ptd = {}
    for r in csv.DictReader(open(matched_path), delimiter="\t"):
        if r["matched_pulsar"] not in ("", "UNKNOWN"):
            ptd[(r["file"], r["mjd"])] = r["matched_pulsar"]
    ffa_match = set()
    for r in csv.DictReader(open(ffa_path), delimiter="\t"):
        if r["verdict"] == "MATCH":
            ffa_match.add((r["file"], r["psr"]))
    cgca_hits = defaultdict(list)
    for path in cgca_paths:
        for r in csv.DictReader(open(path), delimiter="\t"):
            if r["psr"] not in ("", "ERR"):
                cgca_hits[(r["file"], r["mjd"])].append((r["psr"], r["psr_dm"], r["period_ms"], r["dist_deg"]))
    real = set()
    for r in csv.DictReader(open(verified_path), delimiter="\t"):
        if r["verdict"] == "REAL":
            real.add((r["file"], r["mjd"]))
    surv = {}
    for r in csv.DictReader(open(survivors_path), delimiter="\t"):
        surv[(r["file"], r["mjd"])] = r

    rows, seen = [], set()
    for (file, mjd), psr in sorted(ptd.items()):
        s = surv.get((file, mjd), {})
        rows.append([file, mjd, psr, s.get("dm", ""), s.get("width_ms", ""), s.get("snr", ""), "KNOWN_PTD"])
        seen.add((file, mjd))
    for (file, mjd), hits in sorted(cgca_hits.items()):
        if (file, mjd) in seen:
            continue
        s = surv.get((file, mjd), {})
        confirmed = [h for h in hits if (file, h[0]) in ffa_match]
        if confirmed:
            rows.append([file, mjd, ",".join(h[0] for h in confirmed), s.get("dm", ""),
                         s.get("width_ms", ""), s.get("snr", ""), "KNOWN_CGCA_FFA"])
            seen.add((file, mjd))
    for (file, mjd), hits in sorted(cgca_hits.items()):
        if (file, mjd) in seen:
            continue
        s = surv.get((file, mjd), {})
        if file in ident:
            # candidate DM disagreed with the catalog DM, but the beam's blind period
            # search matches this pulsar -> confirmed by periodicity instead of by DM
            rows.append([file, mjd, ident[file][0], s.get("dm", ""),
                         s.get("width_ms", ""), s.get("snr", ""), "KNOWN_CGCA_PERIOD"])
        else:
            rows.append([file, mjd, ",".join(sorted({h[0] for h in hits})), s.get("dm", ""),
                         s.get("width_ms", ""), s.get("snr", ""), "PENDING_CGCA"])
        seen.add((file, mjd))
    for (file, mjd) in sorted(real):
        if (file, mjd) in seen:
            continue
        s = surv.get((file, mjd), {})
        if file in ident:
            rows.append([file, mjd, ident[file][0], s.get("dm", ""), s.get("width_ms", ""),
                         s.get("snr", ""), "KNOWN_CGCA_PERIOD"])
        else:
            rows.append([file, mjd, "UNKNOWN", s.get("dm", ""), s.get("width_ms", ""),
                         s.get("snr", ""), "UNKNOWN"])

    with open(out_path, "w") as f:
        f.write("file\tmjd\tpulsar\tdm\twidth_ms\tsnr\tstatus\n")
        for r in sorted(rows, key=lambda x: (x[6], x[0], x[1])):
            f.write("\t".join(str(v) for v in r) + "\n")
    from collections import Counter
    print(f"[{ts()}] summary: total={len(rows)}", dict(Counter(r[6] for r in rows)), flush=True)


# ---------------- stage: collect ----------------

def _find_png(file, mjd, surv_by_file):
    for cand in surv_by_file.get(file, []):
        if abs(float(cand["mjd"]) - mjd) < 1e-5:
            return cand.get("png", "")
    return ""


def _copy_png(file, mjd, surv_by_file, outdir):
    png_ref = _find_png(file, mjd, surv_by_file)
    if not png_ref:
        return False
    if png_ref.startswith("/data/"):
        png_ref = os.path.join(cfg.get_data_root(), png_ref[len("/data/"):])
    src = png_ref if os.path.exists(png_ref) else None
    if src is None:
        sub = os.path.basename(png_ref).split("_cfbf")[1]
        cands = glob.glob(os.path.join(cfg.get_cands_root(), f"{file}_*_cfbf{sub}"))
        if cands:
            src = cands[0]
    if src and os.path.exists(src):
        dst = os.path.join(outdir, os.path.basename(src))
        if not os.path.exists(dst):
            shutil.copy2(src, dst)
        return True
    return False


def stage_collect(summary_path, survivors_path, pending_dir, unknown_dir):
    surv_by_file = defaultdict(list)
    for r in csv.DictReader(open(survivors_path), delimiter="\t"):
        surv_by_file[r["file"]].append(r)
    os.makedirs(pending_dir, exist_ok=True)
    os.makedirs(unknown_dir, exist_ok=True)
    p_ok = p_miss = u_ok = u_miss = 0
    for r in csv.DictReader(open(summary_path), delimiter="\t"):
        if r["status"] == "PENDING_CGCA":
            if _copy_png(r["file"], float(r["mjd"]), surv_by_file, pending_dir):
                p_ok += 1
            else:
                p_miss += 1
        elif r["status"] == "UNKNOWN":
            if _copy_png(r["file"], float(r["mjd"]), surv_by_file, unknown_dir):
                u_ok += 1
            else:
                u_miss += 1
    print(f"[{ts()}] collect: pending copied={p_ok} missing={p_miss} | unknown copied={u_ok} missing={u_miss}", flush=True)


# ---------------- CLI ----------------

STAGES = ["index", "analyze", "match", "dm", "cgca", "ffa", "summary", "collect"]


def main():
    ap = argparse.ArgumentParser(description="Unified wide-pulse pipeline")
    ap.add_argument("stages", nargs="+", choices=STAGES, help="stages to run, in order")
    ap.add_argument("--cands-dir", default=cfg.get_cands_root())
    ap.add_argument("--prefix", default="all")
    ap.add_argument("--inputs-prefix", default=None,
                    help="read intermediate tables with this prefix (default: same as --prefix); "
                         "lets you re-run summary/collect on an existing chain")
    ap.add_argument("--identity", default=None,
                    help="period-identity TSV from identify_periods.py "
                         "(default: period_identity_<inputs-prefix>.tsv if it exists)")
    ap.add_argument("--meta", default=DEFAULT_META)
    ap.add_argument("--dm-workers", type=int, default=8)
    ap.add_argument("--dm-limit", type=int, default=0, help="limit DM tasks (testing)")
    ap.add_argument("--cgca-skip-ptd", action="store_true", help="skip PTD-known files in CGCA")
    ap.add_argument("--cgca-threads", type=int, default=3)
    ap.add_argument("--ffa-ddm", type=float, default=15.0)
    ap.add_argument("--ffa-dist", type=float, default=1.0)
    ap.add_argument("--ffa-workers", type=int, default=4)
    args = ap.parse_args()

    out_root = cfg.get_out_dir()
    os.makedirs(out_root, exist_ok=True)
    P = os.path.join(out_root, f"{args.prefix}_")
    IP = os.path.join(out_root, f"{args.inputs_prefix or args.prefix}_")
    identity_path = args.identity or (
        os.path.join(out_root, f"period_identity_{args.inputs_prefix}.tsv")
        if args.inputs_prefix
        else None
    )
    paths = {
        "index": P + "candidates.tsv",
        "analyze_in": P + "candidates.tsv",
        "events": P + "events.tsv",
        "survivors": P + "survivors.tsv",
        "matched": P + "matched_ptd2.tsv",
        "verified": P + "unknown_verified.tsv",
        "cgca": P + "cgca_results.tsv",
        "cgca_ptd": P + "cgca_results_ptdfiles.tsv",
        "ffa": P + "ffa_verify.tsv",
        "summary": P + "summary.tsv",
    }
    inputs = {k: (IP + v[len(P):] if v.startswith(P) else v) for k, v in paths.items()}
    cgca_paths = [inputs["cgca"]]
    if not args.cgca_skip_ptd and os.path.exists(inputs["cgca_ptd"]):
        cgca_paths.append(inputs["cgca_ptd"])

    for stage in args.stages:
        if stage == "index":
            stage_index(args.cands_dir, args.meta, paths["index"])
        elif stage == "analyze":
            stage_analyze(inputs["analyze_in"], paths["events"], paths["survivors"])
        elif stage == "match":
            stage_match(inputs["survivors"], paths["matched"])
        elif stage == "dm":
            stage_dm(inputs["survivors"], inputs["matched"], args.meta, paths["verified"],
                     workers=args.dm_workers, limit=args.dm_limit)
        elif stage == "cgca":
            stage_cgca(inputs["verified"], args.meta, paths["cgca"], skip_ptd=args.cgca_skip_ptd,
                       threads=args.cgca_threads)
        elif stage == "ffa":
            stage_ffa(cgca_paths[0], paths["ffa"], ddm_tol=args.ffa_ddm, dist_tol=args.ffa_dist,
                      workers=args.ffa_workers)
        elif stage == "summary":
            stage_summary(inputs["matched"], cgca_paths, inputs["ffa"], inputs["verified"],
                          inputs["survivors"], paths["summary"], identity_path=identity_path)
        elif stage == "collect":
            stage_collect(paths["summary"], inputs["survivors"],
                          os.path.join(out_root, "pending_cgca"), os.path.join(out_root, "unknown_cands"))


CGCA_URL = "https://pulsar.cgca-hub.org/search"

if __name__ == "__main__":
    main()
