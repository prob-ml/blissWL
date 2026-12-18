# Two-stage flow matching for DC2: implementation plan (revised 2026-12-08)

Goal: make the two-stage procedure an official part of `images_to_maps`, trained and evaluated on
one aligned sky grid ("mosaic") covering all cached tracts. Train/val/test become sky regions, and
metrics reach scales larger than a tract.

1. **Stage 1, cross-fitted NPE.** The paper's mean-field NPE is trained twice, once on each of two
   tract folds. Every tract's per-tile summaries (mean, log SD) come from an NPE whose fold
   excludes that tract.
2. **Stage 2, field flow.** A conditional flow-matching velocity network is trained on the mosaic
   of out-of-fold summaries, in random windows from the train region. It is validated on the val
   band and evaluated on the test region, which is sampled in one network pass.

**Conventions**
- Training and sampling use a LightningModule, a LightningDataModule and Hydra YAML configs
  (`instantiate`, ModelCheckpoint/TensorBoardLogger), run through `images_to_maps/dc2/train.py`.
- Training length is counted in epochs.
- Nothing is committed without approval.

**Decisions taken:** the 34 currently cached tracts, no more; 2 NPE folds, 30 epochs each, with the
smaller local NPE architecture (section 4);
the pilot code moves to `two_stage/pilot/`; the splits in `plan_splits.png`.

## 0. Facts this plan rests on

**DC2 sky map: what the papers say**
- 2010.05926 §VII.1:
  - Tracts and patches use LSST's "Rings" sky map, per DRN §4.1.1.
  - Each tract is 7 × 7 patches of 4100 × 4100 px at 0.2″, with patches overlapping by 100 px.
  - Tracts are about 1.6° squares, all patches in a tract share one WCS, and tracts overlap their
    neighbours by at least 1′.
- DRN §2.1: the WFD footprint is about 300 deg², centred at RA 61.863°, Dec −35.790°.
- Neither paper states the tract projection or orientation, so these come from the coadd FITS
  headers.

**What the coadd headers show** (e.g. tract 3834)
- **Projection and orientation:**
  - `RA---TAN`/`DEC--TAN`, with CRVAL at the tract centre and CRPIX = (14000, 14000), the centre
    of a 28000-px tract (7 patches × a 4000-px stride).
  - CD = diag(−0.2″, +0.2″) with no rotation terms. So each tract is a gnomonic projection about
    its own centre, with +y north at the centre and +x toward decreasing RA.
- **Ring layout:**
  - Ring centres are spaced 1.48763° in Dec, exactly 180°/121 (a rings sky map with 120 rings).
  - Within a ring, tracts are spaced evenly in RA: 1.865°, 1.827° and 1.791° for the three
    cached rings.
  - Because every tract is north-up at its own centre, grids of neighbouring tracts are rotated
    relative to each other. This is meridian convergence: 1.1° within a ring and 0.2–0.9°
    between rings.

**Our tile grid on each tract**
- 108 × 108 tiles of 256 px, covering tract pixels [0, 27648) in both axes. Tile (r, c) is
  centred at (256c + 127.5, 256r + 127.5); row 0 is south.
- Measured overlaps of these tile grids: about 6 tile columns within a ring and about 4 rows
  between rings. The union of tract cells has no gaps.

**Other facts**
- The tile `ra`/`dec` stored in the caches are galaxy-averaged, so all geometry uses the WCS.
- The stage-2 network is fully convolutional, with per-tile LayerNorm and no spatial statistics.
  It runs on maps of any size, and its conditioning has 24 summary channels plus valid and
  summaries-present channels.
- NPE cost: about 0.1 GPU-hours per tract-epoch, from the 4-tract runs (40–66 h for 100 epochs).
- Lessons from the multi-tract study (`results/dc2/two_stage/multitract/RESULTS.md`):
  - Stage 2 must see out-of-fold summaries.
  - The 4-tract NPE was much better calibrated on its own training tracts (error/SD variance
    ratio 1.06–1.24) than elsewhere (1.2–2.75).
  - The large arm overfit after about 17k steps.
  - Prior draws must not share a seed across regions.

## 1. Sky grid (`images_to_maps/dc2/mosaic.py`)

**Projection:** Lambert azimuthal equal-area (ZEA) centred on the DC2 WFD centre (61.863°,
−35.790°). One grid covers all of DC2.
- Tile areas are exact everywhere.
- Measured distortion: N/E scale 1.002/0.998 at the ends of the cached strip, and 1.001/0.999 at
  the far corner of the WFD.

**Pitch:** 0.8533′ (51.2″ = 256 px), as now.

**Orientation:** the same convention as the tracts: +y north and +x toward decreasing RA at the
projection centre. Existing D4 and shear-sign conventions carry over unchanged.

**Shear frame:** γ_grid = γ_radec · e^{−2iψ}, where ψ is the angle of local north from +y.
- Measured ψ is ±5.5–6.0° at the strip ends; up to 8° at the WFD corners. Leaving it out would
  mix the components by up to about 20%.
- Applied to truth shear and to the NPE shear summary channels.
- Within a single tract, ψ is at most about 0.5°, which is why per-tract work could ignore it.

**Ownership:** each grid tile is owned by the nearest tract centre among the tracts whose tile
grid covers it (LSST-style inner cells). Every split region is a union of tract cells.

**Module contents:** `MosaicGrid` (projection, extent, pixel↔sky, ψ), tract WCS loading from the
r-band patch `0,0` header (as in `generate_dc2_cache.tract_grid`), tract↔grid maps, and the
ownership map.

## 2. Truth on the mosaic

Truth is binned directly on the grid from the galaxy catalog parquet. There is no interpolation.
The rules are the cache's:
- `truth_type == 1`, matched cosmoDC2 id, deduplicated with `is_unique_truth_entry`;
- plain per-tile means of `convergence`, `shear_1`, `shear_2`;
- true-z bin edges [0, 0.763, 1.120, 1.593].

Shear is rotated to the grid frame, and per-tile counts are kept.

**Gates:**
1. Per tract, mosaic-truth convergence spectra agree with the native cached truth.
2. Shear frame and sign check: Kaiser–Squires of the mosaic truth κ, correlated against the
   grid-frame truth γ, both near the strip ends and in the centre. Correlation must be high
   everywhere with the rotation applied, and lower without it at the ends. This confirms the
   direction and sign of ψ empirically rather than by assumption.

## 3. Splits (recorded in `two_stage/splits/dc2_34.yaml` before any training)

As in `plan_splits.png`:

| Region | Tracts |
|---|---|
| Test (9) | 3640–3642, 3834–3836, 4032–4034 |
| Stage-2 val band (3) | 3639, 3833, 4031 |
| Stage-2 train (22) | the rest |

NPE folds over the 25 non-test tracts:

| Fold | Tracts |
|---|---|
| A (13) | 3632–3636, 3826–3829, 4023–4026 |
| B (12) | 3637–3639, 3830–3833, 4027–4031 |

**General rule, which also covers uneven folds.** Each NPE `k` has a fold made of `train_k` and
`val_k` tracts.
- A tract's summaries must come from an NPE whose fold excludes it.
- Tracts in no fold, including all test tracts, take summaries from one designated NPE (NPE_A).
  So test summaries and most training summaries come from the same network.

The splits file lists `train_k`, `val_k` and the tract→NPE source map explicitly. Uneven folds,
your suggestion, are then a change to the splits file, not to code. For example, each NPE trains
on about 6 tracts, and the remaining non-test tracts get NPE_A summaries.

**Default: even folds.** More training tracts per NPE should give better and more uniformly
calibrated summaries; the 4-tract NPE's train vs held-out calibration gap is the warning. The
cost depends on tract-epochs, so uneven folds save time only if epochs are not increased to
compensate.

**NPE val (checkpoint selection):** one tract inside each NPE's own fold, proposed 3828 for A and
3832 for B. It never comes from a tract that NPE will summarize.

**Overlap rule (no truth leakage through tract overlaps).** Neighbouring tracts overlap, so the
same sky, and the same galaxies' truth, appears in two tracts.
- Measured on the mosaic: about 980 tiles owned by each fold lie inside the other fold's tract
  grids, and 831 test-owned tiles lie inside fold-B tract grids.
- Without a rule, NPE_A would train on truth for tiles whose summaries it later provides, and
  NPE_B would train on test-region truth.
- So NPE_k trains and validates only on crops whose 4 × 4 interior tiles are all owned, on the
  mosaic, by fold-k tracts. Other crops of fold-k tracts are dropped, using the data module's
  existing `exclude_file_list_path`.
- Gate: count the tiles in NPE_k's training and val interiors that are owned outside fold k.
  It must be zero.

## 4. Stage 1: cross-fitted NPE

**Training**
- `config_train_npe_crossfit.yaml` reads `fold=A|B` from the splits file.
- Same settings as the paper NPE except the architecture and epochs (decided 2026-12-08): the
  paper architecture (ch_max 1024, no initial downsample, more up layers) runs out of memory on
  the local 11 GB GPUs even in 16-bit mixed precision, so the folds use 512 / initial
  downsample / no extra up layers, the variant of the earlier local runs. About 1 crop/s, so 2.4 h
  per epoch; `max_epochs` 30 (about 260k steps, twice where a 2-tract run of this architecture
  peaked; the cosine schedule follows it).
- Run with `python -m images_to_maps.dc2.train --config-name config_train_npe_crossfit fold=A`.
  The two folds run in parallel on 2 GPUs, about 2 days. They read the same NFS cache, and the
  B0 sampling was disk-bound, so check throughput in the first epoch.
- Before trusting the checkpoint, check the val loss has flattened. If not, extend.

**Summaries**
- Generalize `cache_npe_summaries.py` to take the tract→checkpoint map from the splits file and
  write per-tract native summaries as now.
- Then map onto the mosaic through ownership. Two candidate methods:
  - **Nearest native tile of the owning tract** (preferred if the check below allows). Values
    are untouched, so each tile's mean and SD are exactly what the NPE produced. Positions jitter
    by up to half a tile.
  - **Area-weighted** average of the owning tract's native tiles. Positions are preserved, but
    the map is smoothed.
- Analytic estimates of what each loses:
  - At ℓ = 3200: nearest keeps a correlation factor of about 0.97; area-weighted keeps about 90%
    of the summary-mean power.
  - At ℓ ≈ 8400: about 0.83 versus about 50% (25% for diagonal modes).
  - Negligible below ℓ ≈ 2000 for both.
- Shear channels are rotated by ψ. Output: `mosaic_summaries.npz`, recording the source NPE per
  tile, plus a valid mask carried from the cache's `image_valid_tile_mask`.
- Fallback, only if the resampling check shows a material loss: warp the coadd images onto the
  common grid and re-cache before training the NPEs.
  - Then the NPE tiles are the grid tiles and nothing is resampled.
  - It costs a re-cache (about 2.8 TB and hours to a day), adds noise correlations and some PSF
    broadening from a second warp, and needs the NPE re-validated on warped images.
  - Not planned otherwise.

**Gates**
1. Out-of-fold calibration (clipped z variance, 90% coverage) is similar in fold A, fold B and
   test.
2. Resampling check: power ratio and r(ℓ) of the mosaic NPE means against mosaic truth,
   compared with native NPE means against native truth, for both methods. Default: nearest
   native tile, unless it loses clearly more at ℓ ≳ 3000. Record the choice before stage-2
   training.

## 5. Stage 2 in Lightning/Hydra

**Package `images_to_maps/dc2/two_stage/`:**
- `field_flow.py`: network, D4 helpers, Standardizer, Kaiser–Squires.
- `module.py`: `FieldFlowModule(LightningModule)` with:
  - the flow-matching loss;
  - EMA weights (`AveragedModel`, updated each batch; validation and checkpoints use EMA);
  - AdamW with a cosine-per-epoch schedule;
  - `sample()`.
- `datamodule.py`: `FieldWindowDataModule(LightningDataModule)`. It takes a list of maps, each
  with summaries, truth, a valid mask and a region mask.
  - The mosaic is one map. The Phase 2 per-tract npz files are 30 maps, so the port gate needs no
    extra code.
  - The Standardizer is fit on train tiles only.
  - **Training windows:** random positions; each epoch has a fixed number of windows, about one
    expected visit per train tile.
    - A window may overhang the train region. Tiles outside it are marked invalid (no summaries)
      and are not scored, as the pilot did at tract edges. Train-time and test-time masking then
      match.
    - D4 augmentation, and prior dropout 0.3.
  - **Val:** fixed half-overlapping windows around the val band, with fixed (t, z0) draws. Only
    val tiles are scored; neighbouring summaries are visible as data, train truth never is.
- `config_train_field_flow.yaml` with a single arm: 64-tile windows (55′, one-pass reach
  ℓ ≳ 390), a U-Net with one more level than the pilot large arm so its receptive field is at
  least 64 tiles. A unit test measures the receptive field from input gradients. Chosen for the about 280-tile test rectangle; larger scales come from chaining
  the ODE steps. The arm settings stay in config so the size can change later.
- Checkpoint selection on val loss (the 40-tile arm overfit), with val spread-skill reported.
  Nothing in training or selection reads test-region truth.

**Pilot code moves to `two_stage/pilot/` unchanged.** Imports in the results notebooks and
scripts that use it are updated in place, using nbformat for notebooks:
- `results/dc2/two_stage/{small,large,npe_samples}/notebook`;
- `multitract/tract_3834/*/notebook`;
- `multitract/run_phase*_eval.sh`;
- `prior_boot.py`.

**Port gate:**
1. On a fixed batch with fixed seeds, the Lightning loss equals the pilot loss.
2. A short large-arm run on the Phase 2 tract data reproduces the early val curve (best 0.389
   near step 17k).

## 6. Sampling and evaluation

**Sampling** (`sample_mosaic.py`, Hydra)
- 200 samples of the test and val regions in one pass, 10 ODE steps.
- Conditioned on test and val summaries only. Train-region tiles are marked invalid, so
  memorized training truth cannot reach the test region; the val band is the context margin.
- Distinct seeds for every region and for prior draws.
- Shear by zero-padded Kaiser–Squires over the whole sampled region, compared with grid-frame
  truth.

**Evaluation** (`evaluate_mosaic.py`)
- The largest rectangle inside the test region, apodized. Measured on the grid: 300 × 243 tiles,
  4.27° (Dec) × 3.46°, ℓ_f ≈ 84 on the long side.
- Sampled region (test + val): 4.20° × 4.93°.
- The pre-registered metrics of the multi-tract study.
- Bands A, B and C as before, plus **D: ℓ < 234** (beyond a tract).
- Also scored on 108 × 108 sub-boxes, for direct comparison with Phase 2. This also shows any
  band-A cost of resampling.
- **Uncertainties:** spatial-block jackknife for ℓ ≳ 300. Band D has only tens of modes, so it
  is reported with mode counts and treated as indicative.
- **Baselines:** B1 (NPE draws from the same summaries); B0 optional.
- **Pre-registration:** written before any test-region sampling.

## 7. Order of work and gates

1. Move the pilot code and update its references. Write the splits file. Build `mosaic.py` with
   unit tests:
   - projection round trip;
   - ψ against an independent finite-difference estimate;
   - ownership covers the strip with no gaps;
   - resampling a constant field returns the constant.
2. Mosaic truth, then the two truth gates.
3. Build the NPE exclusion lists (overlap rule) and check the zero-leak gate, then launch the two
   NPE fold trainings, the long pole (about 2 days). Meanwhile, the Lightning port
   of stage 2 and its gate, on the existing pilot summaries.
4. Out-of-fold summaries, mosaic summaries, then the stage-1 gates and the resampling choice.
5. Train the 64-tile stage-2 arm on the mosaic; select the checkpoint on val.
6. Pre-register, sample and evaluate the test region, then write `RESULTS.md`.

## Log of implementation (deviations and findings)

- 2026-12-08, step 1: pilot code moved to `two_stage/pilot/` (imports and the checkpoint path
  updated; pilot tests pass). `mosaic.py` + `test_mosaic.py` (11 tests). The cached tile
  positions match the WCS tile centres (mean offset < 0.0005 tile).
- Step 2: the merged catalog of tract 4228 (north of 4026/4027) was missing from
  `dc2_wl_catalog`; it was built with the cache's own code (`TractCatalogCache`), after which no
  owned tile is empty. Gates: r(mosaic, native) >= 0.9937 over all tiles of every tract; fitted
  shear rotation follows psi from +5.4 to -5.4 deg (each block within 0.7 deg).
- Step 3: the fold rule samples each interior tile at 9 x 9 points including edges and corners
  (5 x 5 missed corners; the 33 x 33 gate caught 7 tiles). Kept crops: A 9369 (108 dropped), B
  8552 (196 dropped); zero kept tiles touch sky owned outside their fold. `dc2.py` now allows an
  empty test split when no test regions are given. NPE folds launched 2026-12-08 20:29 (GPUs 2, 6).
- Stage 2 port (Lightning/Hydra): `datamodule.py`, `module.py`, `config_train_field_flow.yaml`
  (map source as the `field_flow_maps` config group), `config_train_field_flow_portcheck.yaml`.
  Tests (`test_field_flow_port.py`): windows, val set and Standardizer identical to the pilot on
  real summary files; loss bit-identical; lr schedule equal to the pilot's. An epoch is 1000 steps
  (`limit_train_batches`), as the pilot's evaluation interval. Measured receptive fields (input
  gradients at the centre): 3-level U-Net 273 tiles (90% of the gradient within 93), 4-level
  (the 64-tile arm, 21.5M params) at least 512 (90% within 159); both exceed their training
  windows, as the pilot large arm did.
- Resampling choice (dry run on the paper-NPE summaries): area-weighted keeps r(l) of the NPE mean
  at 0.99-1.00 of native at every l (a fixed smoothing; power 0.90 at l 3300, 0.61 at 7400), while
  nearest loses correlation (0.97 at 3300, 0.84 at 7400) with power kept. Correlation is the
  information stage 2 can use, so the default is now `area`; rechecked on the cross-fitted
  summaries.
- Sampling/evaluation dry run (port-check checkpoint, paper-NPE mosaic summaries): sampled box
  342 x 485 tiles; test rectangle 300 x 243 (4.27 x 3.46 deg). With >= 10 modes per bin the
  lowest kept bin is l ~ 207 (12 modes): band D (l < 234) holds one bin, so it is indicative only,
  and its block jackknife is not meaningful (blocks 100 x 81 tiles).
- NPE folds restarted on 4 fit tracts each (2026-12-09). The full-fold runs (`crossfit_<k>_..._cosine30`,
  stopped in epoch 0) read ~190 MB/s from NFS together (crops are ~109 MB), 0.7 crops/s each, with
  the GPUs idle about two thirds of the time: ~4 days. Each fold now trains on `fit` (splits
  file: A 3634, 3827, 4023, 4025; B 3638, 3831, 4028, 4030; one per declination row plus a
  second in the north row, spread in RA, none losing crops to the overlap rule) and validates on
  a 9 x 9 lattice of its val tract's crops (stride 3, offset 1; 81 of 729). Fold membership
  (train + val), the overlap rule and the summary sources are unchanged. Both folds then read
  ~653 GB per epoch, which fits the ~700 GB page cache; an LRU simulation of the shuffled
  epochs gave ~94-100% cache hits from epoch 1 (whole val tracts, 795 GB: ~45%). Gate: 2916
  fit + 81 val crops per fold, no kept tile on sky owned outside the fold (33 x 33). 40 epochs
  (`crossfit4_<k>_512_True_False_cosine40`, ~117k steps; a 4-tract run of this architecture
  peaked at ~50k). Go/no-go in epoch 2: each run >= 1.2 crops/s with NFS reads < ~100 MB/s,
  else run the folds one after the other.
  (The go/no-go was dropped at the user's request: both folds run to the end regardless.)
- Restart 2026-12-09 (user's settings): 3 fit tracts per fold, drawn at random (default_rng(42),
  one per declination row among fold train tracts losing no crops to the overlap rule): A 3632,
  3827, 4024; B 3638, 3831, 4029. Whole val tract (729 crops). 80 epochs, lr 1e-4 cosine to 1e-6
  (as the paper run), seed 42 for weights/augmentation/workers and for the crop shuffle
  (`dc2.py` now forwards `seed` to the data module; default 0 as before). Both folds read
  ~636 GB per epoch, within the page cache. Gate: 2187 fit + 729 val crops per fold, none on
  sky owned outside the fold. Runs `crossfit3_<k>_512_True_False_cosine80`. The 4-tract runs
  (crossfit4_<k>_..._cosine40) were stopped at epochs 36/35; their best checkpoints are kept.
  At their best, NPE A's shear MSE was ~1.05 of the zero baseline on both val tracts and NPE B's
  ~0.80-0.84 (cross-evaluated); A also fit its own training crops ~1.8 nats worse, across all
  its tracts, so A under-trained rather than drew harder data.
- NPE folds finished 2026-12-11 (crash on 2026-12-10 13:06; both resumed from `latest.ckpt`, the
  cosine lr one epoch ahead, accepted). Best val: A epoch 74 (-39.99 on 3828), B epoch 71
  (-39.79 on 3832); copies with sha256 in `mosaic/npe_checkpoints/`. Cross-evaluation
  (`crossval_npe_folds`, `npe_crossval.json`): balance passes (shear-ratio gaps 0.004/0.002,
  val-loss gaps 0.07/0.31 nats); kappa r on 3828 0.67/0.72/0.72/0.65 (A), AJ 0.63/0.72/0.75/0.74.
  Steps 1-3 ran unattended (`run_after_npe.sh`). Calibration (`check_npe_summaries.json`): 90%
  coverage 0.84-0.92; bin-1 shear SDs from NPE A slightly small (fold B and test agree). Area
  resampling: r(l) / native 1.00 at every l, power 0.56-0.61 in the top l bin.
- Port gate 2 (recorded late): the Lightning large arm on the Phase 2 tracts reached val 0.3927 at
  step 18k (pilot 0.389 near 17k).
- Summaries notebook `results/twostage_npesummaries.ipynb`. Findings: (i) both NPEs fail on blank
  images (east edge of 4023: no sources, NaN PSF; SD up to the clamp, |mean| up to 1.8) and on a
  few crops near bright objects; (ii) each NPE has a small constant offset (posterior-mean average
  differs by ~1-2e-3 between NPE A and B, ~0.2-0.4 SD), visible as a step at the fold boundary.
  Decisions (user, 2026-12-11): exclude the bad tiles from stage 2; leave the offsets.
- Bad tiles (`build_bad_tiles`, `mosaic_bad_tiles.npz`): native SD > 20x the channel median in any
  channel, spread to the crop interior, then every mosaic tile resampled from a flagged native
  tile: 538 mosaic tiles excluded, all in the stage-2 train region (3632-3634, 3636, 3637, 3829,
  4023, 4026), none in val/test. They belong to no region (`load_mosaic_maps(bad_tiles=...)`,
  also in `sample_mosaic`). Without the exclusion the standardizer's mean-channel scales were
  inflated up to 7.6x (shear_1 bin 1: 0.0130 vs 0.0017). The remaining |mean| > 0.15 tiles (17)
  are cluster cores summarized by NPE A (true kappa 0.10-0.30) and are kept.
- Stage-2 smoke run on the mosaic: 6.2 steps/s, peak 3.5 GB; 60 epochs of 1000 steps ~3 h.
- Stage-2 training settings changed (user, 2026-12-11): no warmup, cosine lr from 1e-4 to 1e-6
  stepped per epoch (as the stage-1 NPE); no gradient clipping (`grad_norm` logged); the
  checkpoint is the epoch with the lowest val loss of the trained weights, which sampling also
  uses. The EMA weights stay in the checkpoint and are scored as `val/loss_ema`. The summary
  standardization and per-bin kappa RMS scaling (fit on train tiles only) are kept. The pilot's
  settings remain as module options (`lr_schedule`, `eval_weights`) and are set in the
  port-check config. Checks: lr equals the per-epoch cosine over a 60-epoch dry run (max error
  4e-12); the pilot loss and lr-schedule tests still pass; a 2 x 300-step run on the mosaic gave
  val 0.97 -> 0.66 (EMA 1.74 -> 1.43, still lagging), grad norm median 1.1, max 2.7.
- **Test region opened 2026-12-11 (user's decision: method development).** The first mosaic runs
  (`mosaic_w64_l4_b64`, `mosaic_w128_l4_b16`; 60 epochs planned) overfit from epoch 4 (val 0.427
  / 0.419 at epoch 3, rising after; train still falling) and were stopped in epoch 9. Their
  epoch-3 checkpoints (lr still at its peak) were sampled (200 samples, val + test box) and
  scored first on the val band (`results/twostage_fieldflow_val.ipynb`), then on the test
  rectangle (`results/twostage_fieldflow_test.ipynb`) to see the large scales. Test-region
  results from here on are therefore not blind: later choices (schedule, window, regularization)
  are made having seen them.
- **57-tract layout (2026-12-12 to 14; user's design).** One stage-1 NPE (E) instead of
  cross-fitting: fit on tracts 3642, 3836, 4034, validated on 4235; stage 2 uses none of that
  sky (`splits/dc2_57.yaml`, `FieldSplits`; tract 3453 unused). Stage-2 regions are rectangles
  of mosaic tiles on the 570 x 1265 grid of the 57 cached tracts: test a 400 x 400 square
  (rows 40-439, cols 196-595), val the strip north of it, train everything west; 332,130 /
  48,402 / 160,000 tiles. Products in `results/dc2/two_stage/mosaic57`; the 34-tract products
  stay in `mosaic` (`layout=dc2_34`). 24 neighbour catalogs were added to `dc2_wl_catalog` so no
  owned tile lacks truth. Of the test square, 50,914 tiles were in the 34-tract test region
  (already scored) and 31,056 in its val band.
- NPE E (`single_E_512_cosine80`, 80 epochs): best val -39.52 at epoch 64 (folds A/B: -39.99 /
  -39.79 on their own val tracts); copy with sha256 in `mosaic57/npe_checkpoints/`. On the AJ
  test square of tract 3828 (unseen by E): kappa r 0.50/0.67/0.72/0.66, AJ 0.63/0.72/0.75/0.74.
- Step 4 on the 57-tract layout (2026-12-14): summaries for the 52 owner tracts (one checkpoint
  hash) and the crop-noise scan, run together (5.6 h). Gates: r(mosaic, native) >= 0.9933 per
  tract; shear rotation within 0.4 deg of psi in all eight column blocks; area resampling keeps
  r(l) at 0.99-1.01 of native. Calibration of kappa by region group: 90% coverage 0.88-0.92,
  variance of z 0.90-1.14. Per-tract kappa r (52 tracts), median 0.65/0.76/0.77/0.71, lowest
  in tract 4023 (0.40-0.47). Bad tiles (`mosaic_bad_tiles.npz`; SD rule and noise rule): 3,817
  mosaic tiles, train 3,714 (mostly the west ends of tracts 3442 and 4023: 79 and 120 crops by
  the noise rule), val 52, test 51. The two test clusters (cols 237-247) cut the largest clean
  test rectangle to 400 x 348 (cols 248-595).
- ODE integrator for stage-2 sampling (2026-12-14; baseline run `mosaic57_w64_l4_b64_blank`, epoch 4):
  `sample.method` = euler | midpoint | rk4 added (default midpoint; the default reproduces earlier
  samples bit for bit). Same-seed runs at 10-160 network evaluations (NFE) on the validation strip
  against midpoint 80 steps: Euler is far off at every cost (e.g. 20 NFE: 14% of the posterior SD
  per sample, 17-36% in power and block spread/skill); RK4 is worse than midpoint at equal NFE
  (5 steps: 6%; 10 steps: 4%); midpoint 10 (20 NFE) differs by 2.8% of the SD, 1.6% in variance,
  0.8% in power and up to 4.7% in 32-tile block spread/skill. Convergence is slow and stalls near
  0.5-1% of the SD (midpoint 40/80 and RK4 20/40 agree pairwise to 0.4-0.8%; midpoint 80 vs RK4 40
  1.0%, not hardware noise: the same run on three GPUs is bit-identical). On the test square,
  midpoint 40 changes r, RMSE, 90% coverage, r(l) and the power ratios by <= 0.01 and spread/skill
  by 1-2%; the large-scale overconfidence (64-tile spread/skill 0.25-0.57) is the model's, not the
  integrator's. Midpoint 10 kept (user's decision); the pre-registered rule (cheapest setting within
  5%/2% of the reference) would have chosen 80 NFE at 4x the cost.
- 102-tract layout (2026-12-15/16; `splits/dc2_102.yaml`, products in `results/dc2/two_stage/mosaic102`):
  45 cached tracts (two rows north, two south) added for stage-2 training only; train 153.0 deg^2
  (67.2 before), val and test tiles unchanged. Stage-1 summaries of the new tracts match the old
  ones in quality; 2,623 train tiles (0.35%) flagged bad, none in val or test. The truth check
  failed narrowly (shear rotation 1.01 deg vs 1.00 deg in the eastern block, from large-scale
  shear of mass outside the footprint); a high-pass version passed (max 0.05 deg). Run
  `mosaic102_w64_l4_b64` (settings of the 57-tract run): best val 0.4166 at epoch 11, stopped after
  epoch 21. On the test square (200 samples, midpoint 10), against the 57-tract run: r of the
  posterior mean 0.705/0.790/0.802/0.748 (0.702/0.78/0.786/0.724); 55' block spread/skill
  0.36/0.55/0.50/0.39 (0.25/0.57/0.36/0.26); 90% coverage of Gaussian-smoothed kappa (sigma 8')
  0.83/0.85/0.84/0.83 (0.78/0.86/0.83/0.78). Remaining large-scale deficit: in bins 1-2 sample power
  is 0.68-0.98 of the truth's at l < 1600 and spread/skill 0.60-0.90 there; the mean-kappa offset of
  the square changes sign between runs. Notebook `results/twostage102_fieldflow_test.ipynb`.
- `smoothed_calibration.py` (2026-12-16): credible intervals and coverage of Gaussian-smoothed
  convergence (unsmoothed, sigma 4' and 8'; normalized convolution over the tiles shown to the
  sampler; tiles with kernel weight >= 0.99 inside it scored; rank intervals). Figures
  `<prefix>_<run>_{credibleintervals,coverageprobs}_smoothed_kappa.png` for both runs above.
- 128-tile windows (2026-12-16; `mosaic102_w128_l4_b16`, batch 16 so each step sees as many tiles;
  else as the 64-tile run): lower best val loss (0.4087, epoch 14; not comparable across window
  sizes) but worse on the test square at every scale (per-tile coverage 0.88; sigma 8' coverage
  0.67/0.72/0.79/0.77; 55' spread/skill 0.17-0.30) and much better on two training-sky squares (55'
  spread/skill 0.60-0.87 vs 0.21-0.35). Larger windows fit the training sky's large scales rather
  than generalizing; not pursued. EMA weights of the 64-tile run (`eval_weights=ema`, val 0.4149):
  slightly worse calibration (sigma 8' coverage 0.78/0.83/0.84/0.84), raw weights kept.
- Edge bands (2026-12-16, `scratch/edgeleak`): on the test square, the band along the edge that
  borders training is not more accurate than the bands along the other edges (16-tile bands, both
  runs), so no sign that training next to the test square helps it. All samples to this date were
  drawn with the val and test summaries shown together (one box).
- dc2_102g layout (2026-12-17; `splits/dc2_102g.yaml`, products in `results/dc2/two_stage/mosaic102g`): val 18.1
  deg^2 (tracts 4435-4439 added over the strip's width), a 64-tile gap between train and both val and test (base
  tracts too), train 135.0 deg^2. Every mosaic product is identical to mosaic102's except the region map. From
  here on samples are test-only (`sample.regions=[test]`) and validation windows show val summaries only
  (`data.val_visible=[val]`). Re-sampling the 102-tract run test-only changed r and coverage on the square by
  <= 0.005 (the north band included), so its earlier results stand; it is the baseline below.
- Run `mosaic102g_w64_l4_b64` (settings of `mosaic102_w64_l4_b64`, seed 0; a checkpoint every epoch in
  /nfs/turbo/lsa-regier/scratch/twhit/ckpt/mosaic102g_w64_l4_b64): best val 0.4042 at epoch 11 (EMA 0.4020;
  not comparable with earlier val losses), stopped after epoch 21. On the test square, against the baseline: r of
  the posterior mean 0.702/0.774/0.783/0.728 (0.707/0.790/0.803/0.750); per-tile 90% coverage 0.88 (0.90) and
  spread/skill 0.70-0.82 (0.84-1.00); sigma 8' coverage 0.70/0.75/0.75/0.77 (0.83/0.85/0.84/0.83); 55' block
  spread/skill 0.17-0.26 (0.36-0.54); the square's mean kappa now below the truth in bins 3-4 (-0.0016,
  -0.0033; baseline above it). On two training-sky squares it is better than the baseline (r 0.77-0.83 vs
  0.73-0.81). Edge bands: the east band's margin over the interior is the same in both runs (r +0.02 to +0.05),
  so no sign that the baseline gained from training next to the square. One seed per run: worse calibration
  with less (and gapped) training sky, or run-to-run variation, cannot be told apart. Notebook
  `results/twostage102g_fieldflow_test.ipynb`.
- Training settings on dc2_102g (2026-12-17; one seed each, otherwise as `mosaic102g_w64_l4_b64`): A
  `mosaic102g_w64_l4_b64_pd0.1_e30` (inputs withheld from 10% of windows, cosine over 30 epochs) and B
  `mosaic102g_w64_l4_b64_e30` (cosine over 30 epochs). Best val loss: baseline 0.4042 @ 11 (EMA 0.4020), A 0.4058 @ 6
  (0.4043), B 0.4036 @ 10 (0.4022); withholding fewer inputs overfits sooner, and at epoch 10 a 30-epoch schedule is
  still at 75% of the peak lr. Judged first on the validation region (val-only samples, `scratch/settings/val_score.py`):
  per-tile coverage 0.87-0.90 for all; sigma 8' coverage baseline 0.81/0.82/0.57/0.57, A 0.73/0.64/0.46/0.66, B
  0.82/0.79/0.58/0.66 (all runs' mean kappa too low by 0.002-0.006 in bins 3-4 there); A's posterior mean slightly more
  accurate. Then the test square (test-only samples): sigma 8' coverage baseline 0.70/0.75/0.75/0.77, A
  0.58/0.66/0.68/0.80, B 0.66/0.72/0.75/0.82; bin-1 sample/true power at l < 1200 baseline 0.64-0.85, A 0.65-0.83 (and
  0.80-0.87 at l > 1600), B 0.57-0.68. Neither change helps; the baseline settings stay. Notebook
  `results/twostage102g_settings_test.ipynb`.
- Large-scale training options (2026-12-17, user-approved plan). Stage 2's large-scale errors follow stage 1's
  (scratch/pool/shrinkage.py: 64-tile block errors of the posterior mean correlate 0.83-0.93 with stage 1's after removing
  shrinkage) and its samples are too narrow there (55' spread/skill 0.1-0.3). Two new training options, defaults
  reproducing the earlier loss bit for bit (test_scale_losses.py): `module.loss_scales` (multiscale loss: mean over block
  sizes s of s^2 x the mean squared s x s block mean of the velocity error, blocks weighted by their scored fraction) and
  `module.t_shift` (training times t = u / (u + shift (1 - u)), SD3's shift toward the noise end). Validation is unchanged
  and also logs `val/loss_ms` (the multiscale loss over [1, 4, 16, 64] at the fixed validation times and noise, pooled over
  windows; per-scale terms `val/loss_ms_s<s>`); `EarlyStoppingAll` stops when neither monitored loss has improved for 10
  epochs. Rescoring the baseline's 22 per-epoch checkpoints reproduces the logged val/loss exactly; its terms at s =
  1/4/16/64 are about 0.40/1.75/4.8/13-29 (white error would give ~0.40 each), so the velocity errors are strongly
  correlated at large scales, and the s = 64 term varies a lot between epochs (val/loss_ms 4.9-9.4).
  Arms (one seed; otherwise the baseline `mosaic102g_w64_l4_b64`): (a) `mosaic102g_w64_l4_b64_ms`, loss_scales [1, 4, 16,
  64], checkpoint by lowest val/loss_ms; (b) `mosaic102g_w64_l4_b64_tshift3`, t_shift 3, checkpoint by lowest val/loss;
  (c) the same run as (b), checkpoint by lowest val/loss_ms; (d) the baseline run, checkpoint by lowest val/loss_ms (epoch
  9; val/loss picks 11). Judged on the validation region first (val-only samples; 55' block spread/skill, sigma 4'/8'
  coverage, bins 1-2 power at l < 1200; guards: per-tile coverage and r of the mean within 0.01 of the baseline), then the
  test square once. Caveat: selecting on val/loss_ms favours the arms selected that way on the validation region's
  large-scale scores; the test square is the unbiased comparison.
- Regularised 128-tile runs on dc2_102g (2026-12-17, user-approved; `scratch/reg128/run.sh`). Hypothesis: with one sky
  and cached summaries, stage 2 memorises the training sky's large scales (about 160 independent 64-tile patches, 40 at
  128 tiles), hence overconfident large scales on new sky; the earlier 128-tile run was far better calibrated at 55' on
  training-sky squares than on the test square. A 2 x 2 design, 128-tile windows, batch 16, else the baseline settings,
  checkpoint by lowest val/loss: R0 `mosaic102g_w128_l4_b16` (width 64, dropout 0.1, weight decay 1e-4; 22.7 M
  parameters), R1 `..._do0.3_wd0.1`, R2 `..._c32` (width 32; 5.7 M parameters), R3 `..._c32_do0.3_wd0.1`. Judged on the
  validation region first (55' spread/skill, sigma 4'/8' coverage, power at l < 1200; guards as before) together with
  the two training-sky squares (the train-validation gap in 55' spread/skill; for R0 also at epoch 3 and its last
  epoch), then the test square once. Checkpoints and samples on NFS (`ckpt/<run>`, `reg128/`).
  Changed on 2026-12-17 (user): no training-sky squares and no R0 early/last checkpoints; judged on the validation
  region and the test square only.
- Results of both sets (2026-12-17; logs in `scratch/scale_runs/logs`, `scratch/reg128/logs`; notebooks
  `results/twostage102g_scale_runs.ipynb`, `results/twostage102g_reg128.ipynb`; 200 samples each). Run (a) was stopped
  by hand in epoch 43 (its val/loss_ms best had been epoch 11 since 18:26); R0-R3 early-stopped, checkpoints at epochs
  12/16/18/18. Bins 1/2/3/4:
  Validation region (214 x 400): baseline r .70/.78/.79/.73, sigma 8' coverage .81/.82/.57/.57, 55' spread/skill
  .50/.45/.10/.12. (a) far too wide (per-tile spread/skill 2.7-3.1, coverage .99, sample power 1.2-1.9x true); (b) r
  .69/.78/.79/.73, sigma 8' .78/.81/.76/.76, 55' .27/.40/.30/.50; (c) r .70/.79/.79/.73, sigma 8' .82/.78/.62/.63, 55'
  .47/.38/.12/.14; (d) r .68/.76/.76/.70, sigma 8' .84/.87/.80/.79, 55' .59/.75/.32/.43; R0 r .69/.78/.79/.73, sigma 8'
  .82/.85/.82/.80, 55' .47/.60/.59/.54; R1-R3 worse than R0 at large scales (sigma 8' .54-.75, 55' .10-.33).
  Test square (400 x 400): 7' block coverage and 55' spread/skill: baseline .84/.86/.85/.84, .17/.26/.18/.22 (r
  .70/.77/.78/.73); (a) .94-.97, .28-1.16 (r .65-.74; too wide); (b) .81-.84, .16/.35/.25/.24; (c) .84-.86,
  .19/.26/.22/.27 (r as baseline); (d) .86-.88, .29/.41/.32/.26 (r .69/.74/.74/.68); R0 .83-.85, .17/.30/.31/.27 (r
  .67/.76/.77/.71); R1 .79-.82, .14-.25; R2 .79-.83, .08-.37; R3 .80-.85, .09-.28 (r .70/.78/.79/.73).
  Conclusions: none improves the test square's large scales usefully (55' spread/skill <= 0.41 for every usable
  checkpoint); (d) gains most (+0.04-0.15) at a cost of 0.01-0.05 in r; regularisation and a smaller network make large
  scales worse, so memorisation of the training sky is not supported as the cause (or not fixable this way);
  validation-region gains (R0, d) largely did not transfer to the test square, so large-scale scores on 18 (validation)
  or 36 (test) independent 55' blocks are too noisy to select checkpoints on. The baseline's field-mean kappa is low in
  bins 3-4 (validation -2.8e-3/-6.1e-3 vs truth; test -1.6e-3/-3.3e-3, stage 1 -0.9e-3/-1.6e-3); checkpoints without
  this offset ((d), R2) still have 55' spread/skill ~0.3, so the offset is not the whole story. Baseline kept.
- Overnight ablation on dc2_102g (2026-12-18; user-approved; `scratch/ablation/`: driver.py, wave3b.py, wave4.py,
  summarize.py; logs/driver.log has every launch and decision; checkpoints on NFS `scratch/twhit/ablation/abl_*`).
  Goal: lower the usual val/loss (fixed validation windows, times and noise) of `mosaic102g_w64_l4_b64`. 37 runs, one per
  GPU, each the baseline with listed overrides (early-stopping patience 6). Training is not bit-reproducible on these
  GPUs (two runs with identical first epochs differed by 1.4e-4 at epoch 0), so seeds were replicated.
  Best val/loss (EMA weights in brackets):
  * baseline (60-epoch cosine from 1e-4), seeds 0/1/2: 0.4042/0.4026/0.4021, mean 0.4030, spread 0.0022 (0.3996-0.4020).
  * 12-epoch cosine at 1e-4: 0.4051/0.4061/0.4066 (worse: decaying early stops learning; the baseline keeps improving at
    the high lr until epoch ~12, so it was limited by learning speed, not overfitting). 20-epoch cosine: 0.4042/0.4052.
  * Regularisers (12-epoch, 1e-4): weight decay 0.05 0.4073, inputs withheld from 50% of windows 0.4079, dropout 0
    0.4112: none helps; dropout 0.1 does.
  * Peak lr: 2e-4 stable (12-epoch 0.3991/0.3998; 20-epoch 0.3989; 60-epoch with early stopping 0.3977/0.3987, EMA
    0.3951/0.3951). 3e-4 0.3989 (one seed). 4e-4 without clipping is unstable: seed 0 0.3976, seeds 1-3 diverged in the
    first 250-1200 steps (training loss to ~2, i.e. zero velocity, never recovering); 6e-4 diverged; most architecture
    runs at 4e-4 diverged. A 1000-step warmup alone did not prevent it (0.4113).
  * **Gradient clipping at 1.0 fixes it: 12-epoch cosine at 4e-4 + clip 1.0: 0.3943/0.3944/0.3951 (seeds 1, 2, 0; EMA
    0.3937/0.3942/0.3948), mean 0.3946, 0.0084 (2.1%) below the baseline mean, ~4x its seed spread.** At 6e-4 + clip:
    0.3944/0.3959. 60-epoch schedule at 4e-4 + clip: best 0.4091 at epoch 3 (no decay, no improvement).
  * Architecture (one seed each at 2e-4 unless noted; reference 12-epoch 2e-4 mean 0.3995): 3 blocks per level
    0.3969/0.3984 (and with 4e-4 + clip 0.3945/0.3945, the same as 2 blocks), 1 block 0.4043, 5 levels 0.4004, base width
    96 0.4009, channel cap 512 0.4058 (with 4e-4 + clip 0.4060). More capacity does not help; the baseline U-Net stays.
  * Validation-region samples (200, val-only, `scratch/ablation/logs/val_score.log`, `val_calib.log`) of the two clipped
    4e-4 runs vs the baseline: r of the posterior mean 0.707/0.789/0.800/0.748 and 0.702/0.792/0.803/0.751 (baseline
    0.695/0.782/0.791/0.734); per-tile 90% coverage 0.886-0.893 (0.870-0.889); sigma 8' coverage 0.878/0.878/0.777/0.831
    and 0.835/0.823/0.673/0.828 (0.809/0.817/0.571/0.574); 55' block spread/skill 0.79/0.72/0.29/0.46 and
    0.56/0.47/0.18/0.44 (0.50/0.45/0.10/0.12); field-mean kappa offset in bins 3-4 -0.9e-3/-1.8e-3 and -1.5e-3/-2.0e-3
    (-2.2e-3/-5.2e-3). The lower loss comes with better calibration at every scale. These settings were selected on this
    region's val/loss; the test square has not been sampled.
  Recommended settings: lr 4e-4, gradient_clip_val 1.0, max_epochs 12 (cosine per epoch to 1e-6), else as the baseline.
- Adopted 2026-12-18 (user-approved): stage-2 defaults in `config_train_field_flow.yaml` are now lr 4e-4, gradient_clip_val
  1.0, max_epochs 12 (cosine per epoch), batch 64; the port-check config pins its 60 epochs. The test square was sampled once
  with `abl_cos12_lr4e-4_clip1_s1` (epoch 11; checkpoint and samples in NFS `scratch/twhit/stage2_102g/`), added to
  `twostage102g_fieldflow_test.ipynb` as `102g, lr 4e-4` (tag 102gclip; the run used where one run is shown) and copied to
  the poster. Test square, convergence bins 1-4, against `mosaic102g_w64_l4_b64`: r of the posterior mean 0.715/0.781/
  0.796/0.746 (0.702/0.774/0.783/0.728); 90% coverage unsmoothed 0.887/0.888/0.889/0.885 (0.879/0.885/0.884/0.880),
  sigma 4' 0.838/0.865/0.877/0.865 (0.794/0.832/0.824/0.816), sigma 8' 0.782/0.825/0.876/0.850 (0.695/0.754/0.752/0.773);
  field-mean offset of the posterior mean -3.4e-4/-3.3e-4/-1.1e-4/+8.2e-4 (-4.5e-4/-6.5e-4/-1.6e-3/-3.3e-3); rms posterior
  SD / rms(mean - actual) 0.85/0.89/0.92/0.94 (0.84/0.90/0.91/0.91): still slightly overconfident, most in bin 1.
