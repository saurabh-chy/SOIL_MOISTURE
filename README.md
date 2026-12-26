# Sensors do not fail at random

Failure-aware evaluation of soil-water reconstruction in agricultural sensor networks.

Field networks of soil-moisture sensors lose a large share of their readings, and gap-filling
methods are usually tested by hiding readings **at random**. Real sensors fail in long,
seasonal outages that often take out every depth at a station at once. This repository
learns failure patterns from a network's own quality-control record, replays them as test
masks, and compares the results with random masks of the same size.

Networks:

- **Cook Agronomy Farm** (Washington, USA): one 37 ha dryland field, 42 stations x 5 depths (30-150 cm), 2007-2016.
- **OZNET** (Murrumbidgee, Australia): regional network, 38 stations x 4 depth slots (surface, 0-30, 30-60, 60-90 cm),
  2001-2021 (analysed 2006-2010, when the network was complete). Data via ISMN.

## Results

Cook Farm 2011-2015 and OZNET 2006-2010 in depth (16 target/donor year pairs each), plus 16 further ISMN networks
on four continents (1,289 stations; `results/multi/`, Figure 7).

![Figure 2](figures/fig2_rmse_by_mask.png)

| Finding | Cook Farm | OZNET |
| --- | --- | --- |
| Readings missing | 34.5% | 22.7% |
| Missing days in outages > 30 days | 91% | 80% |
| All depths missing together, given any (if independent) | 60% (0.5%) | 49% (0.4%) |
| Best model (GRIN-style): RMSE random point -> replayed outages | 0.008 -> 0.052 (7.1x) | 0.009 -> 0.045 (5.1x) |
| Kendall's tau, random-point vs replayed rankings | 0.47 | 0.55 |
| 95% interval coverage under real outages, tuned on random gaps | 39% | 53% |
| ... tuned on realistic (replayed) gaps | 92% | 93% |
| Truly dry days missed, random gaps -> real outages | 1% -> 20% | 4% -> 49% |
| Error change from training on replayed gaps | -3% (n.s.) | -6% |
| Top 20% of stations' share of extra error when one is lost | 55% | 58% |
| Optimism gap positive in every season and wetness class | yes | yes |

Across all 18 networks the optimism gap was positive for boosted trees and persistence in 18/18 networks
(median +241% and +274%), for kriging in 13/13 and for IDW anomaly and climatology in 17/18 (median +17-19%).

Full tables: [`results/tables.md`](results/tables.md); 18-network table: [`results/multi/summary_networks.csv`](results/multi/summary_networks.csv). Figures 1-8: [`figures/`](figures/) (Figure 1 = `fig1_mask_types`, the mask schematic; the manuscript's Figures 2-8 are files `fig1`-`fig7`).
Methods: climatology, persistence, IDW, IDW anomaly, residual kriging, boosted trees, an
ST-GapFill-style LSTM and a GRIN-style graph recurrent network (TensorFlow re-implementation
of the GRIN design). As a check, the authors' original GRIN code was run under the same masks on a GPU:
it was 2-11% more accurate and showed the same optimism gap (+647% at Cook Farm, +457% at OZNET;
`results/grin_official/comparison.csv`).

## Repository layout

```
src/failmask/        the package
  caf.py             load Cook Farm into a station x depth x day cube
  masks.py           random point, random block and replayed-outage masks
  features.py        climatology, IDW, anomaly IDW, persistence, gap length
  kriging.py         residual ordinary kriging with per-depth exponential variograms
  lstm.py            correlation-selected neighbours + bidirectional LSTM
  ismn_net.py        load an ISMN network download (e.g. OZNET) into the same cube
  enhance.py         training on realistic gaps, interval coverage, storage decisions
  grin.py            GRIN-style graph recurrent imputation (TensorFlow re-implementation)
  failmodel.py       two-level Markov failure simulator for model-based masks
  api.py             realistic_masks() and optimism_gap(): the three-line entry point
  experiment.py      run every method under every mask for one target year
scripts/
  failure_census.py             failure census and logistic failure model (any network)
  run_mask_experiment.py        main experiment (one CSV per target year)
  run_enhancements.py           coverage, decisions, training on realistic gaps
  run_extended.py               model-based masks + per-station errors
  robust_stats.py               station / year-pair / two-way bootstraps
  gee_failure.py                failure model with cluster-robust (GEE) inference
  node_influence.py             extra error when each station is lost (E5)
  run_strata.py                 accuracy by season and wetness class
  run_gapaware.py               gap-aware prediction intervals; plant-available-water irrigation triggers (Cook Farm)
  run_synthetic.py              synthetic known-truth test of scoring bias
  run_multinetwork.py           census + optimism gap for any ISMN network (one command per network)
  summarize_multinetwork.py, make_fig7.py   18-network summary, gap prediction, Figure 7
  run_grin_official.py          authors' original GRIN under the same masks (GPU; resumable)
  compare_grin_official.py      official GRIN vs the GRIN-style re-implementation
  year_sensitivity.py           gaps and rankings leaving out target/donor/calendar years
  run_review_masks.py           spatially shuffled replay; alternative installation definition
  summarize_review.py           summaries of the two analyses above (results/review/)
  make_fig_masks.py             Figure 1: the four mask types on real data
  summarize_mask_experiment.py  RMSE, gap, rank and depth tables
  make_figures.py, make_tables.py  Figures 1-6 and Tables 1-3
pilot/               the original pilot scripts, kept for the record (superseded by src/ and scripts/)
results/             result tables and per-year-pair rows (CSV); results/oznet/ for OZNET,
                     results/multi/ for the 16 further networks, results/grin_official/ for the GRIN check
figures/             publication figures (PNG 300 dpi + PDF)
manuscript/          current manuscript draft (Word export)
data/                data download instructions (raw data are not stored here)
notebooks/           download_data.ipynb (data); official_grin_local.ipynb (authors' GRIN on your own GPU);
                     official_grin_colab.ipynb (same on a Colab GPU)
tests/               pytest checks of the mask generators
```

## Use it on your own network

```bash
pip install git+https://github.com/saurabh-chy/SOIL_MOISTURE.git
```

```python
from failmask import load_ismn_network, realistic_masks, optimism_gap
cube = load_ismn_network("path/to/ismn_download", network="SCAN", slots="auto")
days, truth, masks = realistic_masks(cube, target_year=2015, donor_year=2014)
# masks["replay"], masks["random_block"], masks["random_point"]: hide these recorded values,
# reconstruct them with your method, and compare errors (optimism_gap(rmse_replay, rmse_point))
```

## Quick start

```bash
pip install -r requirements.txt
# 1. download and unzip the Cook Farm data into data/raw/caf  (see data/README.md)
# 2. run the experiment (about 1 minute per target year on a laptop CPU)
python scripts/run_mask_experiment.py --raw data/raw/caf --targets 2012 2013 2014 2015
# 3. summarise
python scripts/summarize_mask_experiment.py results
# 4. failure census, coverage and decisions
python scripts/failure_census.py --network caf --raw data/raw/caf
python scripts/run_enhancements.py --network caf

# OZNET (after downloading from ISMN, see data/README.md)
python scripts/failure_census.py --network oznet --raw data/raw/oznet --years 2006 2010
python scripts/run_mask_experiment.py --network oznet --raw data/raw/oznet \
    --pool 2006 2007 2008 2009 2010 --targets 2007 2008 2009 2010 --out results/oznet
python scripts/summarize_mask_experiment.py results/oznet
python scripts/run_enhancements.py --network oznet --out results/oznet

# GRIN-style model (about 3 minutes per target year on a CPU), extended analyses, outputs
python scripts/run_mask_experiment.py --targets 2012 2013 2014 2015 --methods GRIN-style --tag _grin
python scripts/run_extended.py --network caf && python scripts/robust_stats.py caf
python scripts/gee_failure.py caf && python scripts/node_influence.py --network caf
python scripts/run_mask_experiment.py --network oznet --raw data/raw/oznet --pool 2006 2007 2008 2009 2010 \
    --targets 2007 2008 2009 2010 --methods GRIN-style --tag _grin --out results/oznet
python scripts/run_extended.py --network oznet && python scripts/robust_stats.py oznet
python scripts/gee_failure.py oznet && python scripts/node_influence.py --network oznet
python scripts/run_strata.py --network caf && python scripts/run_strata.py --network oznet
OMP_NUM_THREADS=1 python scripts/run_gapaware.py --network caf   # and --network oznet
python scripts/run_synthetic.py
python -m pytest -q tests
python scripts/make_figures.py && python scripts/make_tables.py && python scripts/make_fig_masks.py

# robustness checks added after internal review
python scripts/year_sensitivity.py
OMP_NUM_THREADS=1 python scripts/run_review_masks.py --network caf --shuffle   # and --network oznet
OMP_NUM_THREADS=1 python scripts/run_review_masks.py --network caf --inst lastvalid
python scripts/summarize_review.py
python scripts/run_gapaware.py --network caf --paw_only --mads 0.4 0.5 0.55 0.6
python scripts/run_synthetic.py 20      # 20 synthetic fields per scenario (resumable)

# 16 further ISMN networks (download as in data/README.md, unzip into data/raw/ismn/)
for n in SCAN SNOTEL USCRN SOILSCAPE TxSON iRON PBO_H2O REMEDHUS SMOSMANIA HOBE FMI RSMN TERENO CTP_SMTMN MAQU SASMAS; do
  OMP_NUM_THREADS=1 python scripts/run_multinetwork.py $n
done
python scripts/summarize_multinetwork.py && python scripts/make_fig7.py

# official GRIN check (NVIDIA GPU; about 35 min per target year at 50 epochs; resumes if stopped)
python scripts/run_grin_official.py --caf data/raw/caf --oznet data/raw/oznet --out results_grin
# copy results_grin/rows_* to results/grin_official/caf and results_grin/oznet/rows_* to results/grin_official/oznet, then
python scripts/compare_grin_official.py
```

Run a subset of methods with `--methods climatology persistence IDW "IDW anomaly" kriging "boosted trees" LSTM`.

### Pilot analyses (superseded; kept for the record)

```bash
cd pilot
CAF_RAW=../data/raw/caf python load.py      # builds daily.pkl, xy.pkl, ver.pkl
python census.py && python h1.py            # failure census and logistic failure model
python masks.py && python summarize.py      # pilot mask experiment
python pilot2.py && python sum2.py          # training on realistic gaps, storage decisions, interval coverage
```

## Data

Cook Agronomy Farm sensor network: Gasch, C.K., Brown, D.J. et al., USDA Ag Data Commons,
doi:[10.15482/USDA.ADC/1349683](https://doi.org/10.15482/USDA.ADC/1349683). Please cite the
data set and Gasch et al. (2015, *Spatial Statistics*) when using it.

OZNET and the 16 further networks: International Soil Moisture Network (Dorigo et al., 2021);
OZNET: Young et al. (2008), Smith et al. (2012). Network references for all networks are listed in the
manuscript's Supplement S11 and in `ismn_reference.bibtex` in the ISMN download.

## Citation

Manuscript in preparation (Saurabh Choudhary and Sachin Malhotra, KIET Ghaziabad): *Sensors do not fail at random: realistic outage testing changes the
accuracy, uncertainty and decision value of soil-water reconstruction across 18 sensor networks.*
Citation details will be added on publication.

## Licence

Code: MIT (see `LICENSE`). Data remain under their providers' licences.
