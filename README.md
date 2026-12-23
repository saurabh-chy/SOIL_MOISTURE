# Sensors do not fail at random

Failure-aware evaluation of soil-water reconstruction in agricultural sensor networks.

Field networks of soil-moisture sensors lose a large share of their readings, and gap-filling
methods are usually tested by hiding readings **at random**. Real sensors fail in long,
seasonal outages that often take out every depth at a station at once. This repository
learns failure patterns from a network's own quality-control record, replays them as test
masks, and compares the results with random masks of the same size.

Primary site: R.J. Cook Agronomy Farm (Washington, USA), 42 stations x 5 depths (30-150 cm),
2007-2016. Planned additional sites: OZNET (Australia), TERENO Rollesbroich (Germany).

## Current results (Cook Farm, 16 target/donor year pairs, 2011-2015)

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

Method rankings change between random and real outages (mean Kendall's tau 0.41). In the
pilot study, prediction intervals tuned on random gaps covered only 39% of true values at
the nominal 95% level under real outages, and wrong dry-day calls rose from 0.5% to 7.9% of
station-days. See `results/` for the tables.

## Repository layout

```
src/failmask/        the package
  caf.py             load Cook Farm into a station x depth x day cube
  masks.py           random point, random block and replayed-outage masks
  features.py        climatology, IDW, anomaly IDW, persistence, gap length
  kriging.py         residual ordinary kriging with per-depth exponential variograms
  lstm.py            correlation-selected neighbours + bidirectional LSTM
  experiment.py      run every method under every mask for one target year
scripts/
  run_mask_experiment.py        main experiment (one CSV per target year)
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

## Citation

Manuscript in preparation: *Sensors do not fail at random: realistic outage testing changes the
accuracy, uncertainty and decision value of soil-water reconstruction in agricultural sensor
networks.* Citation details will be added on publication.

## Licence

Code: MIT (see `LICENSE`). Data remain under their providers' licences.
