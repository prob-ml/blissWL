# blissWL

This repository is part of the [Bayesian Light Source Separator (BLISS)](https://github.com/prob-ml/bliss) software family. It implements two forms of neural probabilistic weak lensing inference. The first infers convergence maps from images, and the second infers LambdaCDM parameters from convergence maps.

Code for ["Neural Posterior Estimation for Tomographic Weak Lensing Mass Mapping"](https://arxiv.org/pdf/2609.07833) is in `images_to_maps`. The figures and tables can be reproduced using the notebooks in `images_to_maps/dc2`.

Code for ["Neural Posterior Estimation for Inferring Weak Lensing Shear"](https://arxiv.org/pdf/2607.09867) is in `images_to_maps`. The figures and tables can be reproduced using the notebooks in `images_to_maps/descwl`.

## Installation

Create a virtual environment and install dependencies:

```bash
uv venv
source .venv/bin/activate
uv sync
```

Default data paths in the configs can be overridden on the command line (e.g., `paths.dc2_cache=...` for DC2 training, or `output_dir=...` and `data_dir=...` for maps to cosmology).

## Images to maps

This module implements neural posterior estimation (NPE) for inferring weak lensing shear and convergence from LSST-like images. It supports two applications:

1. **DC2**: Infer tomographic mass maps for the [DC2 Simulated Sky Survey](https://data.lsstdesc.org/doc/dc2_sim_sky_survey)
2. **descwl-shear-sims**: Infer constant shear from images generated with [`descwl-shear-sims`](https://github.com/timwhite0/descwl-shear-sims)

### DC2

#### Generate cached data

```bash
python -u images_to_maps/dc2/generate_dc2_cache.py --write-catalogs
```

This reads the DC2 coadds and truth/object tables from `/nfs/turbo/lsa-regier/dc2_nersc`, joins them to CosmoDC2 lensing quantities, and writes overlapping 2048 x 2048 padded crops (images and 8 x 8 tile target maps) to `/nfs/turbo/lsa-regier/dc2_wl`. The crops lie on each tract's pixel grid (27 x 27 crops per tract), and their central 4 x 4 tiles tile the tract with no gaps or overlaps. The tracts come from `surveys.dc2.tracts` in `config_train_npe.yaml`. With `--write-catalogs`, every merged per-tract galaxy catalog the generator builds is also saved to `/nfs/turbo/lsa-regier/dc2_wl_catalog/tract_<tract>.parquet`. This includes neighboring tracts whose galaxies fall in crops near the tract edges. The exploratory notebooks read these catalogs. Existing files are skipped unless `--overwrite` is passed.

#### Train

Mean-field Gaussian NPE (`MassMapEncoder`):

```bash
python -m images_to_maps.dc2.train
```

Flow matching:

```bash
python -m images_to_maps.dc2.train --config-name=config_train_flowmatching
```

Both configs train on the padded crops with the network from the paper (`ch_max=1024`, `initial_downsample=false`, `more_up_layers=true`), which needs a GPU with more than 11 GB of memory. The same configs are used on every server; override paths on the command line if needed (e.g., `paths.dc2_cache=...`). Run training from the repository root, since logs and checkpoints are written to `images_to_maps/results/dc2/{npe,flowmatching}/<version>/` relative to the working directory.

#### Sample (flow matching)

```bash
python -m images_to_maps.dc2.stitch_flowmatching_samples --split all --tracts 3828 \
    --ckpt images_to_maps/results/dc2/flowmatching/<version>/checkpoints/encoder_epoch=<epoch>.ckpt \
    --output <output_dir> --num-samples 100
```

This draws posterior samples of the shear and convergence maps for each whole tract passed with `--tracts` (by default, every tract in `surveys.dc2.tracts`). Tract 3828 contains the test region. It integrates a single ODE over the tract, stitching the velocities from each crop's interior at every step, so neighboring crops share one sample. For each tract it writes `tract_<tract>_global_flowmatching_stitched_samples.pt` (samples, posterior mean, true maps, and RA/Dec) and a metrics JSON. Use `--split all`: the sampler needs every crop in a tract, and the test region can be cut out of the tract maps afterwards. If training used command-line overrides, pass the same ones at the end of the sampler command (e.g., `encoder.ch_max=512 encoder.initial_downsample=true encoder.more_up_layers=false`), so the sampler builds the same network. Without `--ckpt` and `--output`, the sampler reads the best checkpoint (`encoder_epoch=<epoch>.ckpt`) from that training run's directory and writes to `global_stitched_samples/` there. Run `--help` for the other options.

#### Kaiser-Squires comparison

`kaiser_squires.py` computes Kaiser-Squires convergence maps on a tract's tile grid, for comparison with NPE. It reads the cached crops, the merged per-tract catalogs written with `--write-catalogs`, the DC2 object catalog, and the DC2 Run2.2i DR6 metacalibration tables. We copied the metacalibration tables from NERSC (alternatively, see [GCRCatalogs](https://github.com/LSSTDESC/gcr-catalogs)); by default they are read from `/nfs/turbo/lsa-regier/dc2_wl_catalog/DC2-prod/Run2.2i/dpdd/Run2.2i-dr6-v2/metacal_table_summary`. Generate the maps used in `kaisersquires.ipynb` from the repository root:

```bash
OUT=images_to_maps/results/dc2/kaiser_squires
python -m images_to_maps.dc2.kaiser_squires --output $OUT/oracle_tract3828_pad40.npz
python -m images_to_maps.dc2.kaiser_squires --shear-source lensed_ellipticity --selection all_detected \
    --output $OUT/perfectshape_all_detected_tract3828_pad40.npz
python -m images_to_maps.dc2.kaiser_squires --shear-source lensed_ellipticity --selection metacal \
    --output $OUT/perfectshape_metacal_tract3828_pad40.npz
python -m images_to_maps.dc2.kaiser_squires --shear-source metacal --selection metacal --test-tiles 0 72 36 108 \
    --output $OUT/metacal_tract3828_pad40_test72.npz
```

Run `--help` for the other options.

#### Notebooks

Before running the results notebooks, copy the best checkpoint from training (in `images_to_maps/results/dc2/npe/<version>/checkpoints/`) to `images_to_maps/dc2/results/checkpoints/`, and set the checkpoint path at the top of each notebook to match.

- **Results**: `images_to_maps/dc2/results/credibleintervals.ipynb`, `crosscorrelation.ipynb`, `inferencetiming.ipynb`, `kaisersquires.ipynb`, `posteriormeanmaps.ipynb`
- **Exploratory**: `images_to_maps/dc2/exploratory/dc2imageandmaps.ipynb`, `ellipticity.ipynb`, `galaxyproperties.ipynb`, `twopoint.ipynb`

### descwl-shear-sims

#### Train ScalarShearEncoder

```bash
python -m images_to_maps.descwl.train
```

Override config values with Hydra syntax, e.g. to train on a different cached dataset:

```bash
python -m images_to_maps.descwl.train paths.cached_data=/path/to/cached_data
```

#### Run AnaCal

Configure settings in `images_to_maps/descwl/config_run_anacal.yaml`.

```bash
python -u images_to_maps/descwl/run_anacal.py
```

#### Notebooks

- **Results**: `images_to_maps/descwl/results/compute_npe_credibleintervals.py`, `credibleintervals.ipynb`, `densityplots.ipynb`, `inferencetime.ipynb`, `scatterplots.ipynb`
- **Exploratory**: `images_to_maps/descwl/exploratory/images.ipynb`

### View training logs

Training logs are saved to TensorBoard. View with:

```bash
tensorboard --logdir=images_to_maps/results/dc2
```

or for descwl:

```bash
tensorboard --logdir=images_to_maps/results/descwl
```

## Maps to cosmology

This module implements inference of cosmological parameters from weak lensing convergence maps. Two methods are supported:

1. **NPE** (neural posterior estimation): Infers a full-rank multivariate normal variational distribution over cosmological parameters.
2. **Flow matching**: Approximates the posterior distribution using a velocity field that transports noise to cosmological parameters via ODE integration.

### Generate convergence maps

Generate synthetic convergence maps using the log-normal forward model from [`sbi_lens`](https://github.com/DifferentiableUniverseInitiative/sbi_lens):

```bash
# LSST Y10 settings (default: 256x256, 10° field)
python -m maps_to_cosmology.generate_maps

# DC2 settings (64x40, 0.91° field)
python -m maps_to_cosmology.generate_maps --config-name=generate_dc2_lognormal
```

Override defaults with Hydra syntax:

```bash
python -m maps_to_cosmology.generate_maps num_maps=50000 output_dir=/path/to/output
```

### Train the encoder

Train with NPE:

```bash
# LSST Y10
python -m maps_to_cosmology.train --config-name=train_npe_lsst_y10

# DC2
python -m maps_to_cosmology.train --config-name=train_npe_dc2
```

Train with flow matching:

```bash
# LSST Y10
python -m maps_to_cosmology.train --config-name=train_flowmatching_lsst_y10

# DC2
python -m maps_to_cosmology.train --config-name=train_flowmatching_dc2
```

Training logs are saved to TensorBoard. View with:

```bash
tensorboard --logdir=maps_to_cosmology/results
```
