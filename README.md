# Reproducible Submission Bundle (`repro_bundle`)

**Paper**: *Diagnosing and Repairing Post-Detection Sifting Losses in Wide Single-Pulse Searches: Blind Validation in the Parkes Multibeam Pulsar Survey* (*Astronomy and Computing* methods manuscript; synchronized Chinese & English PDFs).  
**Author**: Zhengdong Liu (刘正东), School of Physics, Huazhong University of Science and Technology, Wuhan 430074, China (`liuzhengdong09@gmail.com`)

---

## 1. Pipeline Version Provenance
- **Zero-Truth-Leakage Blind Pipeline (v2 finalized vs. v1 pre-revision)**: Backs the Title, Abstract, Highlights, Fig. 1 (`fig_main_blind_v1_v2.pdf`), Figs. 3–5 (`fig3a`, `fig3b`, `fig3c`, `fig4_rate_upper_limit.pdf`), Tables 1–2 (`tab:v1_v2_legacy`, `tab:mickaliger_proxy`), and Table 6 (`tab:rates_main`).
- **Full-Survey Production v2 Run (41,280 PMPS 1-bit `.fil` files; 24,011.86 beam-hours)**: Backs Table 3 (`tab:funnel`), Table 4 (`tab:known_psrs`), Table 5 (`tab:key_cands`), `fig1_sky_and_funnel.pdf`, `fig2_dm_width_distribution.pdf`, `fig5_pm0011_crosstalk.pdf`, and `fig6_pulsar_gallery.pdf`.

---

## 2. Pinned Container & Verbatim CLI Commands

All front-end single-pulse searches and candidate replots execute inside the pinned `ypmen/pulsarx` Docker image:
- **Docker image digest**: `ypmen/pulsarx@sha256:1d2820887609397da4f246373ab61e543e2f668eb7d84c4f53b43863cd29f69b` (image created `2026-01-13T11:57:14.5171887+01:00`).
- **Front-end blind search command**:
  ```bash
  docker run --rm -v /path/to/fil_dir:/filsrc:ro -v /path/to/out_dir:/sim \
    -v "$(pwd)/config/ddplan_wide.txt":/ddplan_wide.txt:ro \
    ypmen/pulsarx@sha256:1d2820887609397da4f246373ab61e543e2f668eb7d84c4f53b43863cd29f69b \
    transientx_fil -v -o /sim/tx_<beam> -t 4 --td 40 --ddplan /ddplan_wide.txt \
    --thre 7 --zapthre 3.0 --maxw 0.5 --baseline 0.0 0.0 -l 20 -f /filsrc/<beam>.fil
  ```
- **Stage 5 replot command**:
  ```bash
  docker run --rm -w /replot_out -v /path/to/sim_dir:/sim:ro \
    -v /path/to/fil_dir:/filsrc:ro -v /path/to/rep_out:/replot_out \
    ypmen/pulsarx@sha256:1d2820887609397da4f246373ab61e543e2f668eb7d84c4f53b43863cd29f69b \
    replot_fil -t 4 --candfile /sim/s4b_<beam>.cands -f /filsrc/<beam>.fil --nw 20
  ```

---

## 3. Environment Configuration (`experiment_scripts/repro_config.py`)

All scripts in `experiment_scripts/` are self-contained and free of hardcoded host paths or mutable image tags. Paths and runtime settings are controlled via environment variables (or CLI flags on `scripts/run_single_pointing_repro.py`):

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `PMPS_DATA_ROOT` | `./data` | Root directory containing `.fil` files (flat `<beam>.fil` or `<PMxxxxxx>_fil_v2/<beam>.fil`) |
| `PMPS_CANDS_ROOT` | `$PMPS_DATA_ROOT/search/wide_sop_td40` | Directory containing precomputed `.cands` files (optional; computed fresh in single-pointing rerun) |
| `REPRO_OUT_DIR` | `./work_out` | Scratch/output directory for intermediate and output products |
| `PULSARX_IMAGE` | `ypmen/pulsarx@sha256:1d282088...` | Pinned `ypmen/pulsarx` SHA-256 digest from `config/pipeline_params.json` |
| `PULSARX_DOCKER_USER` | `$(id -u):$(id -g)` | UID:GID passed to `docker run --user` |
| `ATNF_PSRCAT_PATH` | `./config/atnf_psrcat.txt` | Bundled ATNF pulsar catalog snapshot |
| `DDPLAN_PATH` | `./config/ddplan_wide.txt` | Bundled TransientX 5-tier dedispersion plan |

---

## 4. Directory Structure

```text
repro_bundle/
├── README.md
├── requirements.txt                      # Python dependencies (`reproduce_all.py` uses stdlib only)
├── config/
│   ├── atnf_psrcat.txt                   # Bundled ATNF pulsar catalog snapshot (340 KB)
│   ├── ddplan_wide.txt                   # TransientX 5-tier DM plan (3,150 trials to DM=8,250)
│   └── pipeline_params.json              # Frozen Stage 1–5 v1/v2 thresholds & pinned Docker digest
├── manifests/
│   ├── survey_exposure_weights.json      # 41,280-beam / 24,011.86-hr LOW/MED/HIGH stratum weights
│   ├── stratified_15_backgrounds.tsv     # 15 development background beams (5 LOW / 5 MED / 5 HIGH)
│   └── heldout_15_backgrounds.tsv        # 15 disjoint untouched held-out pointings (5/5/5)
├── results/
│   ├── blind_dev_1650_per_pulse.tsv      # Zero-leakage blind Dev suite (N=1,650)
│   ├── blind_bright_1125_per_pulse.tsv   # Zero-leakage blind Bright-End suite (N=1,125)
│   ├── blind_heldout_750_per_pulse.tsv   # Zero-leakage blind Held-Out suite (N=750)
│   ├── dev_bg15_blind_fp.json            # Un-injected Dev-15 false-positive funnel
│   ├── heldout_bg15_blind_fp.json        # Un-injected Held-Out-15 false-positive funnel
│   ├── fair_matching_audit.json          # Symmetric version-independent v1-only vs v2-only matching check
│   ├── single_pointing_clean_repro.json  # Clean-env 13-beam end-to-end run output (PM0044_033)
│   ├── baseline_legacy_vs_blind_v4.tsv   # Legacy vs Stage 3b vs Blind v1 vs Blind v2 slices
│   ├── baseline_unified_proxy_v4.tsv     # Same-rule single-beam proxy vs Blind v1/v2
│   ├── rate_upper_limits_v4_blind.tsv    # Conditional 95% rate limits (zero-exp-retained CIs)
│   ├── event_level_known_audit.tsv       # Event-level masked Doppler fold audit (4,478 + 346)
│   ├── event_level_known_audit_summary.json
│   └── key_candidates_disposition.tsv    # Key 6 events + Peryton W50_meas & forensic evidence
├── experiment_scripts/
│   ├── repro_config.py                   # Portable path, ATNF catalog, coord & pinned Docker config
│   ├── pipeline.py                       # Core filterbank reader, clustering & multibeam helpers
│   ├── verify_all_ffa_matches.py         # Header/filterbank I/O & FFA pulsar match verifier
│   ├── audit_stage1_pool.py              # Stage 1 hexagonal adjacency pooling & PTD-I tagging
│   ├── audit_stage2_verify.py            # Stage 2 centered 8s MAD, fixed 1.04 zero-DM & >=3/4 SB check
│   ├── audit_stage2b_multibeam.py        # Stage 3 non-adjacent sibling beam RFI verification
│   ├── audit_stage3_identify.py          # Stage 4-v1 FFA + catalog + 3-beam periodic RFI verifier
│   ├── audit_stage3b_wide_clean.py       # Stage 3b 20s red-noise inflation & dropout check (W>=200ms)
│   ├── step3_repro_v2.py                 # Stage 4-v2 bidirectional |z| check & Stage 5-v2 W50_meas
│   ├── run_step2_calibration.py          # 1-bit random bit-flip synthetic pulse injector & runner
│   ├── step3_bright_end_inject.py        # Bright-end fluence calibration injector (1,125 pulses)
│   ├── select_backgrounds.py             # Stratified 15-background selector & red-noise profiler
│   ├── blind_eval_core.py                # Zero-truth-leakage blind Stage 1–5 evaluator & fair matchers
│   ├── run_blind_dev1650_and_bright1125.py # Phase 1 blind Dev-1,650 + Bright-End-1,125 driver
│   ├── run_heldout_validation.py         # Phase 2 disjoint 15-pointing held-out blind validator
│   ├── run_fair_matching_check.py        # Symmetric version-independent post-hoc matching audit driver
│   ├── run_unified_proxy_and_rates.py    # Unified single-beam proxy & fixed-bootstrap rate calculator
│   ├── run_event_level_audit.py          # Candidate-window-masked Doppler fold audit (4,478 + 346)
│   ├── step3_rates_v3.py                 # 2D 13-beam hexagonal union effective solid-angle integrator
│   └── make_submission_figures_v4.py     # Publication figure generator (Fig. 1, Fig. 3a-c, Fig. 4)
└── scripts/
    ├── reproduce_all.py                  # Standalone Python 3 stdlib table & assertion verifier
    └── run_single_pointing_repro.py      # Clean-environment 13-beam end-to-end single-pointing runner
```

---

## 5. Verification & Clean-Environment 13-Beam Rerun Instructions

### A. Offline Verification of Headline Tables & Assertions (Zero Dependencies)
From the `repro_bundle/` root directory, run:
```bash
python3 scripts/reproduce_all.py
```
This uses only Python 3 standard library modules and `results/`, verifying pointing disjointness, rescue attributions, per-pointing held-out gains (`15/15`), symmetric fair-matching agreement (`diff_v1 = 0`, `diff_v2 = 0`), event-level audit totals, and all headline numbers.

### B. Clean-Environment End-to-End 13-Beam Single-Pointing Rerun (`PM0044_033`)
To run the full raw-data reproduction from scratch on a single 13-beam PMPS pointing (e.g., held-out pointing `PM0044_033`, beams `PM0044_03311.fil`–`PM0044_033D1.fil` from CSIRO DAP) without any survey-wide database or precomputed server `.cands` files:
```bash
# 1. Install Python requirements (numpy, scipy, matplotlib, riptide-ffa) and pull pinned Docker image
pip install -r requirements.txt
docker pull ypmen/pulsarx@sha256:1d2820887609397da4f246373ab61e543e2f668eb7d84c4f53b43863cd29f69b

# 2. Place the 13 .fil files in /path/to/13_beam_fils and run from repro_bundle/
python3 scripts/run_single_pointing_repro.py \
  --pointing PM0044_033 \
  --data-root /path/to/13_beam_fils \
  --out-dir /path/to/repro_out \
  --workers 4
```
The script runs the pinned `transientx_fil` container on all 13 un-injected beams to build sibling-beam context, evaluates the un-injected target beam (`PM0044_03311`) through blind Stages 1–5 (`0` FPs), injects the 50 held-out wide pulses (`5 widths × 5 DMs`, Gaussian + Scattered) into two temporary `.fil` files, runs pinned `transientx_fil` + `replot_fil` + blind `W50_meas` + both joint and version-independent fair matching, cleans temporary `.fil` files, and outputs `/path/to/repro_out/single_pointing_summary.json` and `single_pointing_per_pulse.tsv`.

**Verified clean-environment benchmark (`results/single_pointing_clean_repro.json`)**: Executed on `PM0044_033` with only the bundle and 13 `.fil` files (`env -i`), completing end-to-end in `148.7 s` with `0` un-injected FPs, blind recovery `v1 = 0/50 -> v2 = 37/50` (`fair_diff = 0`, `ambig = 0`), and `50/50` exact pulse-by-pulse agreement with `results/blind_heldout_750_per_pulse.tsv`.
