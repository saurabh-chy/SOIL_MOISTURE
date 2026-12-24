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
- Planned: TERENO Rollesbroich (Germany).

## Current results

### Cook Farm (16 target/donor year pairs, 2011-2015)

Mean RMSE (m3/m3) of reconstructed daily water content:

| Method | Random point | Random block | Replayed real outages | Replay vs random point |
| --- | --- | --- | --- | --- |
| LSTM (ST-GapFill style) | 0.0133 | 0.0476 | 0.0542 | +315% |
| Boosted trees | 0.0102 | 0.0507 | 0.0542 | +439% |
| Residual kriging | 0.0498 | 0.0497 | 0.0564 | +13% |
| IDW anomaly | 0.0503 | 0.0500 | 0.0567 | +13% |
| Climatology | 0.0567 | 0.0552 | 0.0618 | +9% |
| Persistence | 0.0103 | 0.0759 | 0.0700 | +596% |
| IDW (raw values) | 0.0765 | 0.0756 | 0.0896 | +17% |

### OZNET (16 target/donor year pairs, 2006-2010)

| Method | Random point | Random block | Replayed real outages | Replay vs random point |
| --- | --- | --- | --- | --- |
| Boosted trees | 0.0140 | 0.0432 | 0.0491 | +252% |
| Residual kriging | 0.0422 | 0.0427 | 0.0498 | +17% |
| IDW anomaly | 0.0434 | 0.0438 | 0.0507 | +16% |
| LSTM (ST-GapFill style) | 0.0205 | 0.0468 | 0.0524 | +156% |
| Persistence | 0.0158 | 0.0570 | 0.0585 | +272% |
| Climatology | 0.0573 | 0.0576 | 0.0636 | +11% |
| IDW (raw values) | 0.0682 | 0.0697 | 0.0720 | +5% |

### Both networks

| Finding | Cook Farm | OZNET |
| --- | --- | --- |
| Readings missing (analysis period) | 34.5% | 22.7% |
| Missing days in outages > 30 days | 91% | 80% |
| All depths missing together, given any (vs if independent) | 60% (0.5%) | 49% (0.4%) |
| Kendall's tau, random vs replay rankings | 0.41 | 0.43 |
| 95% interval coverage under real outages, tuned on random gaps | 39% | 53% |
| ... tuned on realistic (replayed) gaps | 92% | 93% |
| Wrong dry-day calls, random gaps -> real outages | 0.5% -> 7.9% | 1.3% -> 10.3% |
| Truly dry days missed, random gaps -> real outages | 0.9% -> 19.8% | 3.9% -> 48.9% |
| Error change from training on replayed gaps | -3% (n.s.) | -6% |

Tables: `results/` (Cook Farm) and `results/oznet/`.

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
  experiment.py      run every method under every mask for one target year
scripts/
  failure_census.py             failure census and logistic failure model (any network)
  run_mask_experiment.py        main experiment (one CSV per target year)
  run_enhancements.py           coverage, decisions, training on realistic gaps
  summarize_mask_experiment.py  tables for the paper
pilot/               the original pilot scripts (failure census, logistic model,
                     decision and interval-coverage analysis); being migrated into src/
results/             result tables (CSV)
data/                data download instructions (raw data are not stored here)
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
```

Run a subset of methods with `--methods climatology persistence IDW "IDW anomaly" kriging "boosted trees" LSTM`.

### Pilot analyses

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

OZNET: International Soil Moisture Network (Dorigo et al., 2021), network OZNET
(Young et al., 2008; Smith et al., 2012). See `ismn_reference.bibtex` in the ISMN download.

## Citation

Manuscript in preparation: *Sensors do not fail at random: realistic outage testing changes the
accuracy, uncertainty and decision value of soil-water reconstruction in agricultural sensor
networks.* Citation details will be added on publication.

## Licence

Code: MIT (see `LICENSE`). Data remain under their providers' licences.
