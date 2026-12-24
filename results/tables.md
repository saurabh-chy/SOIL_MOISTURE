## Table 1. Sensor failures are not random

|                                                     | Cook Farm         | OZNET             |
|:----------------------------------------------------|:------------------|:------------------|
| Readings missing                                    | 34.5%             | 22.7%             |
| Median outage (days)                                | 11                | 5                 |
| Missing days in outages > 30 d                      | 91%               | 80%               |
| P(miss | missed yesterday)                          | 0.986             | 0.964             |
| P(miss | recorded yesterday)                        | 0.008             | 0.011             |
| All depths together, given any (if independent)     | 60% (0.5%)        | 49% (0.4%)        |
| Days > 90% of network missing                       | 399 of 3346       | 0 of 1826         |
| Missing share by month (min-max)                    | 18%-48%           | 16%-31%           |
| Missing share by station (min-max)                  | 13%-56%           | 2%-76%            |
| GEE: month (Wald chi2, df, p)                       | 992, 11, 1.1e-205 | 233, 11, 1.1e-43  |
| GEE: year                                           | 1160, 9, 4.7e-244 | 21, 4, 2.7e-04    |
| GEE: depth                                          | 0.7, 4, 0.95      | 6.6, 3, 0.09      |
| GEE: sensor type                                    | 1.0, 1, 3.2e-01   | 179.0, 3, 1.4e-38 |
| GEE: wetness OR per SD (95% CI)                     | 1.16 (1.06-1.27)  | 0.99 (0.98-1.01)  |
| Top 20% of stations' share of extra error (kriging) | 55%               | 58%               |

## Table 2. Reconstruction RMSE (m3/m3) by mask type, optimism gap and rank

| method        |   Cook Farm: random point |   Cook Farm: random block |   Cook Farm: replayed | Cook Farm: gap (95% CI, pairs)   | Cook Farm: rank point -> replay   |   OZNET: random point |   OZNET: random block |   OZNET: replayed | OZNET: gap (95% CI, pairs)   | OZNET: rank point -> replay   |
|:--------------|--------------------------:|--------------------------:|----------------------:|:---------------------------------|:----------------------------------|----------------------:|----------------------:|------------------:|:-----------------------------|:------------------------------|
| GRIN-style    |                    0.0077 |                    0.044  |                0.052  | +612% (+503% to +726%)           | 1 -> 1                            |                0.0089 |                0.0391 |            0.0452 | +412% (+376% to +450%)       | 1 -> 1                        |
| LSTM          |                    0.0133 |                    0.0476 |                0.0542 | +315% (+265% to +363%)           | 4 -> 2                            |                0.0205 |                0.0468 |            0.0524 | +156% (+143% to +170%)       | 4 -> 5                        |
| boosted trees |                    0.0102 |                    0.0507 |                0.0542 | +439% (+360% to +514%)           | 2 -> 3                            |                0.014  |                0.0432 |            0.0491 | +252% (+230% to +273%)       | 2 -> 2                        |
| kriging       |                    0.0498 |                    0.0497 |                0.0564 | +13% (+6% to +20%)               | 5 -> 4                            |                0.0422 |                0.0427 |            0.0498 | +17% (+12% to +23%)          | 5 -> 3                        |
| IDW anomaly   |                    0.0503 |                    0.05   |                0.0567 | +13% (+7% to +19%)               | 6 -> 5                            |                0.0434 |                0.0438 |            0.0507 | +16% (+11% to +22%)          | 6 -> 4                        |
| climatology   |                    0.0567 |                    0.0552 |                0.0618 | +9% (+1% to +17%)                | 7 -> 6                            |                0.0573 |                0.0576 |            0.0636 | +11% (+7% to +15%)           | 7 -> 7                        |
| persistence   |                    0.0103 |                    0.0759 |                0.07   | +596% (+458% to +729%)           | 3 -> 7                            |                0.0158 |                0.057  |            0.0585 | +272% (+244% to +300%)       | 3 -> 6                        |
| IDW           |                    0.0765 |                    0.0756 |                0.0896 | +17% (+11% to +23%)              | 8 -> 8                            |                0.0682 |                0.0697 |            0.072  | +5% (+2% to +10%)            | 8 -> 8                        |

## Table 3. Decisions based on root-zone storage, and interval coverage

| Network   | Method                                   | Storage RMSE, mm (point -> replay)   | Wrong dry calls, % (point -> replay)   | Dry days missed, % (point -> replay)   | 95% interval coverage (point -> replay)   |
|:----------|:-----------------------------------------|:-------------------------------------|:---------------------------------------|:---------------------------------------|:------------------------------------------|
| Cook Farm | Boosted trees (random-gap training)      | 4.2 -> 37.6                          | 0.5 -> 7.6                             | 1.0 -> 20.3                            | 95% -> 39%                                |
| Cook Farm | Boosted trees (replayed-outage training) | 9.9 -> 36.0                          | 2.2 -> 8.4                             | 5.9 -> 23.5                            | 99% -> 92%                                |
| Cook Farm | IDW anomaly                              | 20.9 -> 39.6                         | 5.9 -> 9.1                             | 14.1 -> 21.4                           | -                                         |
| Cook Farm | Climatology                              | 25.2 -> 47.0                         | 7.8 -> 11.8                            | 22.5 -> 31.8                           | -                                         |
| OZNET     | Boosted trees (random-gap training)      | 2.9 -> 23.2                          | 1.3 -> 10.3                            | 3.9 -> 48.9                            | 95% -> 53%                                |
| OZNET     | Boosted trees (replayed-outage training) | 6.0 -> 21.8                          | 5.0 -> 9.9                             | 13.8 -> 40.1                           | 99% -> 93%                                |
| OZNET     | IDW anomaly                              | 14.2 -> 23.1                         | 12.7 -> 15.2                           | 29.9 -> 36.2                           | -                                         |
| OZNET     | Climatology                              | 18.5 -> 35.1                         | 15.4 -> 15.4                           | 62.5 -> 76.5                           | -                                         |
