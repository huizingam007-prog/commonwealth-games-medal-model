# Commonwealth Games Medal-Share Model

**An autoregressive panel model of medal share by entity across editions 1930–2022, restricted to the ten Glasgow 2026 sports.**

🏆 **Winner of the Methodology Prize** in the Royal Statistical Society's Quantitative Sport Analysis Competition (2026).

---

## What this project is

This is my entry to the **Royal Statistical Society (RSS) prediction competition** for the **Glasgow 2026 Commonwealth Games**. The task: predict the final medal-table ranking of every one of the 74 Commonwealth Games Associations (CGAs, called *entities* below) that will compete in Glasgow. The entry won the competition's **Methodology Prize**.

Glasgow 2026 is a slimmed-down Games with only ten sports, so I built everything around those ten:

1. **Built my own dataset.** I scraped the Wikipedia medal tables for each of the ten sports at every edition from 1930 to 2022 (22 editions). That gives each entity's medal total in those sports only.
2. **Modelled medal share, not medal counts.** Each entity's share of the medals at an edition is explained by its own share at earlier editions (it is *autoregressive*), a fixed per-entity baseline, and whether it is hosting.
3. **Compared three models out of sample** (M0, M1, M2). I picked the one that predicts unseen editions best, not the one that fits the past best.
4. **Checked it on 2022**, then **predicted Glasgow 2026** and turned the predicted shares into a full ranking of all 74 entities. That ranking is my competition submission.

**Headline result:** medal share is strongly persistent and hosting gives a real boost (about +4.5 percentage points). The best model is the simple one: **last edition's share plus a host dummy (M1)**. Its out-of-sample error is 9.8% lower than "same as last time" and 4% lower than the three-lag model. For 2026 it predicts **Australia ≈ 23%, England ≈ 20%, Canada ≈ 12%**, with host Scotland in fourth.

> This README follows the structure of my presentation ([`final_deliverable/cwg_presentation.pptx`](final_deliverable/cwg_presentation.pptx)). The full written report is [`final_deliverable/cwg_model_report_Saebis.docx`](final_deliverable/cwg_model_report_Saebis.docx). The data is described at the [end](#data).

---

## Contents

1. [The models](#1-the-three-models)
2. [The data](#2-the-data)
3. [Calculation & estimation](#3-calculation--estimation-m1-example)
4. [Validation: comparison of different models](#4-validation)
5. [Backtest](#5-2022-backtest)
6. [Glasgow 2026 prediction](#6-glasgow-2026-prediction)
7. [Robustness: tweaking the model](#7-robustness-the-entity-window-threshold)
8. [More data for M1: extending the estimation sample](#8-more-data-for-m1)
9. [Limitations](#9-limitations)
10. [Reproducing the results](#reproducing-the-results)
11. [Data](#data)

---

## 1. The three models

- I model **medal shares instead of raw medal counts**.
- The models are **autoregressive**: an entity's current medal share is explained partly by its own share at previous editions.
- Two of the models include a **host dummy variable**.

**M0, the persistence baseline** (a sanity check with no estimated parameters):

$$\hat{s}_{it} = s_{i,t-1}$$

**M1, the single-lag specification with a host dummy:**

$$s_{it} = \alpha_i + \beta_1 s_{i,t-1} + \gamma H_{it} + \varepsilon_{it}$$

**M2, the full three-lag specification with a host dummy:**

$$s_{it} = \alpha_i + \beta_1 s_{i,t-1} + \beta_2 s_{i,t-2} + \beta_3 s_{i,t-3} + \gamma H_{it} + \varepsilon_{it}$$

### What each term means

| term | meaning |
|---|---|
| $s_{it}$ | medal share: entity *i*'s share of all medals at edition *t* across the ten sports |
| $\alpha_i$ | a fixed per-entity baseline absorbing everything time-invariant about that entity (size, sporting culture, funding) |
| $H_{it}$ | the host dummy: 1 if the entity hosts the Games, 0 otherwise |
| $\beta_1, \beta_2, \beta_3$ | the coefficients on the three lags: how strongly an entity's previous medal share carries over to the current edition. Assumed constant across editions and entities |
| $\gamma$ | the coefficient on the host dummy: the estimated size of the home boost |
| $\varepsilon_{it}$ | the error term, assumed i.i.d. across entities and editions |

### Why shares, not raw medal counts?

The medal pool is not constant. It grew enormously as these sports added events, so a raw count of 20 medals means something very different in 1950 and 2022. Shares make performance comparable across editions.

### Why a host dummy variable?

The host entity is assumed to have an advantage.

---

## 2. The data

### Source and scope

- I scraped the **10 sports on the Glasgow 2026 programme** from the Wikipedia per-sport, per-edition medal tables.
- **1930–2022, 22 editions.**
- Sports included: athletics, swimming, 3x3 basketball, artistic gymnastics, boxing, judo, track cycling, netball, weightlifting and lawn bowls.

### What data goes into the model?

- Entities with at least one medal from 1930 to 2022
- Entities that have competed at least **8 times** (8 valid windows)
- Each window needs the entity to have competed at the previous 3 editions

The **32 modelled entities account for 94.1% of all medals awarded.**

### Historical cases worth mentioning

- **South Africa** left the Commonwealth in 1961 and returned in 1994.
- **1986 Edinburgh boycott:** 32 of roughly 59 entities withdrew over the perception that Britain was shielding the apartheid regime in South Africa. Only the absent entities are treated as missing for 1986; those who competed keep their results.
- **Southern / Northern Rhodesia** are mapped to Zimbabwe and Zambia respectively.

---

## 3. Calculation & estimation: M1 example

The model is fitted with the **least-squares dummy-variable (LSDV) estimator**:

$$\hat{\theta} = (X^\top X)^{-1} X^\top y$$

The design matrix $X$ has **376 rows** (one per window) and **34 columns**: lag1, host, and a 0/1 dummy for each of the 32 fitted entities.

### Significance testing of the coefficients

p-values and intervals use a t-distribution with 342 residual degrees of freedom. Standard errors are clustered by entity.

| term | coef | clustered SE | t | p | 95% CI |
|---|---:|---:|---:|---:|---|
| lag1 | 0.2681 | 0.0638 | 4.20 | 0.000 | [0.1426, 0.3935] |
| host | 0.0445 | 0.0100 | 4.45 | 0.000 | [0.0249, 0.0642] |

**Conclusion:** lag1 and host are not noise. Hosting adds about 4.5 percentage points of medal share.

<details>
<summary><b>The entity fixed effects (α) for M1</b></summary>

| entity | windows | α | | entity | windows | α |
|---|---:|---:|---|---|---:|---:|
| Australia | 19 | +0.1760 | | Bahamas | 8 | +0.0041 |
| England | 19 | +0.1465 | | Tanzania | 8 | +0.0035 |
| Canada | 19 | +0.0906 | | Samoa | 10 | +0.0034 |
| South Africa | 8 | +0.0527 | | Botswana | 8 | +0.0032 |
| New Zealand | 19 | +0.0406 | | Mauritius | 10 | +0.0018 |
| Kenya | 11 | +0.0312 | | Papua New Guinea | 9 | +0.0016 |
| Scotland | 19 | +0.0287 | | Fiji | 12 | +0.0016 |
| India | 8 | +0.0233 | | Singapore | 14 | +0.0016 |
| Wales | 19 | +0.0212 | | Guyana | 8 | +0.0012 |
| Jamaica | 11 | +0.0168 | | Barbados | 11 | +0.0010 |
| Northern Ireland | 15 | +0.0138 | | Isle of Man | 14 | +0.0007 |
| Uganda | 9 | +0.0092 | | Bermuda | 12 | +0.0006 |
| Trinidad and Tobago | 11 | +0.0078 | | Eswatini | 11 | +0.0005 |
| Ghana | 11 | +0.0076 | | Cayman Islands | 9 | +0.0003 |
| Malaysia | 10 | +0.0070 | | Malta | 8 | +0.0003 |
| Pakistan | 8 | +0.0045 | | Vanuatu | 8 | +0.0002 |

</details>

### M2 coefficients (for comparison)

M2 adds lag2 and lag3:

| term | coef | clustered SE | t | p | 95% CI |
|---|---:|---:|---:|---:|---|
| lag1 | 0.2927 | 0.0534 | 5.48 | 0.000 | [0.1875, 0.3978] |
| lag2 | −0.1212 | 0.0598 | −2.03 | 0.043 | [−0.2387, −0.0037] |
| lag3 | 0.1071 | 0.0557 | 1.92 | 0.055 | [−0.0025, 0.2167] |
| host | 0.0439 | 0.0093 | 4.70 | 0.000 | [0.0255, 0.0623] |

---

## 4. Validation

Each model is validated by **forward-chaining**: fit on all editions before the test edition, predict the test edition, repeat.

**Average RMSE: M0 0.0229, M1 0.0206, M2 0.0215.**
M1 is 9.8% better than the persistence baseline M0 and 4.2% better than M2. Adding lag2 and lag3 (M2) overfits the data.

| test edition | n | M0 RMSE | M1 RMSE | M2 RMSE |
|---|---:|---:|---:|---:|
| 1962 | 7 | .0485 | .0224 | .0313 |
| 1966 | 17 | .0368 | .0345 | .0259 |
| 1970 | 21 | .0170 | .0290 | .0277 |
| 1974 | 19 | .0179 | .0152 | .0177 |
| 1978 | 21 | .0283 | .0216 | .0248 |
| 1982 | 22 | .0198 | .0181 | .0176 |
| 1986 | 13 | .0292 | .0378 | .0441 |
| 1990 | 13 | .0429 | .0226 | .0224 |
| 1994 | 16 | .0091 | .0208 | .0165 |
| 1998 | 16 | .0117 | .0179 | .0207 |
| 2002 | 30 | .0173 | .0196 | .0209 |
| 2006 | 31 | .0192 | .0173 | .0197 |
| 2010 | 32 | .0194 | .0135 | .0147 |
| 2014 | 32 | .0153 | .0145 | .0136 |
| 2018 | 32 | .0190 | .0126 | .0124 |
| 2022 | 32 | .0147 | .0126 | .0133 |

---

## 5. 2022 backtest

M1 was refitted on data **through 2018 only**, then used to predict 2022.

- RMSE **0.0126**, MAE **0.0071** on the share scale
- On the medal-count scale (×635 medals): RMSE **7.98 medals**, MAE **4.48 medals**

| entity | pred share | actual | pred medals | actual medals | error (pp) |
|---|---:|---:|---:|---:|---:|
| Australia | 25.02% | 21.89% | 158.9 | 139 | −3.13 |
| England | 23.52% | 19.84% | 149.3 | 126 | −3.67 |
| Canada | 11.98% | 10.08% | 76.1 | 64 | −1.91 |
| Scotland | 4.26% | 6.30% | 27.0 | 40 | +2.04 |
| New Zealand | 5.44% | 5.83% | 34.5 | 37 | +0.39 |
| India | 3.12% | 4.72% | 19.8 | 30 | +1.61 |
| South Africa | 7.31% | 3.62% | 46.4 | 23 | −3.68 |
| Kenya | 3.99% | 3.15% | 25.3 | 20 | −0.84 |
| Wales | 3.15% | 3.15% | 20.0 | 20 | −0.00 |
| Northern Ireland | 1.80% | 2.68% | 11.4 | 17 | +0.88 |

<p align="center">
  <img src="docs/figures/backtest_2022_pred_vs_actual.png" width="48%" alt="2022 predicted vs actual share">
  <img src="docs/figures/m1_residuals_vs_fitted.png" width="48%" alt="M1 residuals vs fitted">
</p>

*Figure 1 (left): 2022 predicted vs actual share; the dashed line is perfect prediction.*
*Figure 2 (right): M1 residuals vs fitted values (full sample). The spread widens at high fitted shares.*

---

## 6. Glasgow 2026 prediction

| rank | entity | host | M1 share | avg share | M1 95% PI | M2 share | medals @645 |
|---:|---|:---:|---:|---:|---|---:|---:|
| 1 | Australia | | 23.47% | — | [19.81, 27.14]% | 22.48% | 151.4 |
| 2 | England | | 19.96% | — | [16.30, 23.63]% | 20.49% | 128.7 |
| 3 | Canada | | 11.76% | — | [8.09, 15.42]% | 11.43% | 75.9 |
| 4 | Scotland | yes | 9.01% | — | [5.35, 12.68]% | 9.16% | 58.1 |
| 5 | South Africa | | 6.24% | — | [2.58, 9.91]% | 6.17% | 40.2 |
| 6 | New Zealand | | 5.62% | — | [1.96, 9.29]% | 5.75% | 36.2 |
| 7 | Kenya | | 3.97% | — | [0.30, 7.63]% | 4.20% | 25.6 |
| 8 | India | | 3.59% | — | [0.00, 7.26]% | 3.74% | 23.2 |
| 9 | Nigeria\* | | — | 3.08% | — | — | 19.9 |
| 10 | Wales | | 2.96% | — | [0.00, 6.63]% | 2.98% | 19.1 |
| 11 | Jamaica | | 2.31% | — | [0.00, 5.97]% | 2.21% | 14.9 |
| 12 | Northern Ireland | | 2.09% | — | [0.00, 5.76]% | 2.16% | 13.5 |

- Top 12 of 74 entities. 58 are individually ranked, and the 16 with no medal history share rank 59–74.
- \*The 42 entities the model does not fit use their historical average share instead.
- Medal counts scale the predicted share to a 645-medal pool.
- India was hit hard by the 2026 sport programme: several of its strongest sports are not in the ten.

The full 74-entity ranking is in the [Data](#data) section.

<p align="center">
  <img src="docs/figures/top6_share_with_2026_prediction.png" width="85%" alt="Top-6 medal share 1930–2022 with the 2026 prediction">
</p>

*Top-6 medal share 1930–2022, with the 2026 prediction marked by a star. The dotted line is the 1986 Edinburgh boycott.*

---

## 7. Robustness: the entity-window threshold

The model keeps an entity only if it clears a minimum number of windows, set at 8. I tested that minimum against 10 and 12; **8 gives the best out-of-sample accuracy of the three.**

| min windows | entities | windows | coverage | lag1 [95% CI] | host [95% CI] | OOS RMSE |
|---|---:|---:|---:|---|---|---:|
| **8 (headline)** | 32 | 376 | 94.1% | 0.268 [0.14, 0.39] | 0.045 [0.025, 0.064] | **0.0206** |
| 10 | 20 | 277 | 84.4% | 0.250 [0.12, 0.38] | 0.045 [0.025, 0.066] | 0.0220 |
| 12 | 11 | 181 | 75.6% | 0.244 [0.11, 0.38] | 0.047 [0.026, 0.068] | 0.0251 |

---

## 8. More data for M1

M1 needs only one lag, so it can use windows M2 cannot: an entity needs two consecutive valid editions, not four.

- Rebuilding the panel with a one-lag requirement grows it from **376 rows / 32 entities to 538 rows / 39 entities**. Nigeria, Zimbabwe, Zambia and Sri Lanka, among others, would then be modelled.
- But the larger panel is **slightly worse out of sample**, because the entities it adds have noisier, more volatile shares. Its value is coverage and inclusion, not accuracy.

| model / panel | OOS RMSE | OOS MAE |
|---|---:|---:|
| **M1 / 3-lag panel (headline)** | **0.0206** | **0.0129** |
| M1 / 1-lag panel (larger) | 0.0214 | 0.0141 |
| M2 / 3-lag panel (reference) | 0.0215 | 0.0140 |

Training M1 on the broad 39-entity set but scoring only the core 32 gives RMSE 0.0226, against 0.0206 for the narrow fit: the shared slope is dragged towards the noisier newcomers.

---

## 9. Limitations

- **The error term is not i.i.d.**
  - *Not independent:* if one entity does exceptionally well at an edition, it is at the cost of others (shares sum to 1).
  - *Not identically distributed:* entities with larger medal shares have a larger variance (see Figure 2).
- **Sample selection bias (weakened, not eliminated).** The headline model keeps only entities with at least eight windows, which still favours entities that compete continuously. These get modelled; the others do not.
- **Ad hoc approach for unmodelled entities.** The final ranking uses the average of all medal shares for entities with fewer than 8 windows. This was not tested.
- **More data would be preferable.**
- **The fixed effect $\alpha_i$ is time-invariant.** An entity's baseline in a sport can change over 96 years, but $\alpha_i$ is held constant.

---

## Reproducing the results

The project has two pipelines. **Pipeline A** scrapes the medal dataset from Wikipedia; **Pipeline B** builds the panel and fits the models. All scripts live at the repo root (they import each other by name) and every generated file lands in `outputs/`.

```bash
python3 -m venv .venv-model
.venv-model/bin/pip install -r requirements.txt
```

### Pipeline A: scrape the dataset

Optional, since the scraped dataset is already in `outputs/`. The first run fetches from Wikipedia and caches every response in `cache/`; later runs make no network requests.

| # | script | role |
|---|---|---|
| — | `cwg_scraper.py` | core library: MediaWiki fetch/cache, table and podium parsers, nation recognition |
| 2 | `stage2.py` | fetch and parse all 10 sports × 22 editions → `outputs/cwg_scrape_audit.csv` |
| 2b | `stage2b.py` | hand-audited event-level parsing for 8 residual cycling/gymnastics editions |
| 3 | `stage3.py` | nation-name normalisation (Ceylon → Sri Lanka, etc.) |
| 4 | `stage4.py` | assemble the wide table and the participation-driven `0` vs `-` encoding |
| 5 | `stage5_validate.py` | validation report (totals trend, jumps, eyeball columns) |
| — | `run_all.py` | runs stage 2 → stage 4 → stage 5 in one go |

```bash
.venv-model/bin/python run_all.py
```

### Pipeline B: the model

| # | script | produces (`outputs/`) |
|---|---|---|
| 1 | `model_stage1.py` | `model_long.csv`: wide → long, dashes as missing |
| 2 | `model_stage2.py` | `model_shares.csv`: medals → share of the edition total |
| 3 | `model_stage3.py` | `model_masked.csv`: VALID/INVALID mask (1986 boycott handled per entity) |
| 4 | `model_stage4.py` | `model_windows.csv`: 548 strict 4-point lag windows |
| 5 | `model_stage5.py` | `model_hosted.csv`: host dummy |
| 6 | `model_stage6.py` | `model_panel.csv`: 32 entities with ≥ 8 windows (the modelling frame) |
| 7 | `model_stage7.py` | fits M0 / M1 / M2 (console output) |
| 8 | `model_stage8.py` | `model_cv_folds.csv`: forward-chaining validation |
| — | `model_lsdv.py` | LSDV fit of M1, a check that it matches the within estimator, and the threshold sensitivity → `lsdv_*.json`, `lsdv_fixed_effects.csv` |
| — | `model_fixes.py` | shared threshold / square-root / one-lag-panel harness |
| — | `report_data.py` | backtest, 2026 prediction, robustness checks and charts → `model_triage.csv`, `chart_*.png` |

```bash
for s in 1 2 3 4 5 6 7 8; do .venv-model/bin/python model_stage$s.py; done
```

Then compute the coefficients, backtest, 2026 prediction and charts:

```bash
.venv-model/bin/python model_lsdv.py && .venv-model/bin/python report_data.py
```

### Repository layout

```
├── README.md                     this file
├── final_deliverable/            presentation, report, appendix, submission, dataset
├── docs/figures/                 figures used in this README
├── outputs/                      everything the pipelines generate
├── cwg_scraper.py, stage*.py     Pipeline A (scraping)
├── model_*.py                    Pipeline B (modelling)
├── report_data.py                results, prediction and charts
└── requirements.txt
```

---

## Data

### Files

| file | what it is |
|---|---|
| [`final_deliverable/cwg_restricted_totals_1930_2022.csv`](final_deliverable/cwg_restricted_totals_1930_2022.csv) | **The source dataset.** 62 entities × 22 editions: total medals won in the ten Glasgow 2026 sports. A number is a medal count (`0` = competed, won nothing); `-` = did not compete / was not a CGA at that edition. A copy is in `outputs/`, which is where the model reads it from. |
| [`final_deliverable/RSS_pred_comp_submission_Saebis.csv`](final_deliverable/RSS_pred_comp_submission_Saebis.csv) | **The competition submission.** Predicted Glasgow 2026 rank for all 74 CGAs (`Code`, `CGA`, `Rank`). |
| [`final_deliverable/cwg_model_report_appendix.docx`](final_deliverable/cwg_model_report_appendix.docx) | Appendix A: the full 376-row training frame (entity, year, share, lag1, lag2, lag3, host). |
| [`outputs/model_panel.csv`](outputs/model_panel.csv) | The same 376-row modelling frame as a CSV. |
| [`outputs/cwg_scrape_audit.csv`](outputs/cwg_scrape_audit.csv) | One row per scrape/parse attempt, for auditing the dataset. |
| [`outputs/model_cv_folds.csv`](outputs/model_cv_folds.csv) | Per-edition out-of-sample errors from the forward-chaining validation. |
| [`outputs/lsdv_fixed_effects.csv`](outputs/lsdv_fixed_effects.csv) | Estimated entity fixed effects $\alpha_i$ for M1. |

### Medal totals, top entities (excerpt of the source dataset)

| entity | 1930 | 1950 | 1970 | 1990 | 2002 | 2010 | 2014 | 2018 | 2022 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Australia | 7 | 61 | 74 | 136 | 144 | 117 | 103 | 152 | 139 |
| England | 50 | 34 | 56 | 95 | 118 | 87 | 111 | 83 | 126 |
| Canada | 43 | 21 | 45 | 75 | 78 | 43 | 49 | 58 | 64 |
| New Zealand | 6 | 40 | 11 | 38 | 25 | 27 | 35 | 29 | 37 |
| Scotland | 10 | 10 | 19 | 20 | 26 | 13 | 41 | 32 | 40 |
| South Africa | 17 | 16 | - | - | 32 | 25 | 33 | 32 | 23 |
| Wales | 3 | 1 | 12 | 22 | 25 | 17 | 23 | 22 | 20 |
| India | - | - | 3 | 27 | 34 | 30 | 27 | 21 | 30 |

### Full Glasgow 2026 predicted ranking (the submission)

<details>
<summary>All 74 CGAs</summary>

| Rank | Code | CGA |
|---:|---|---|
| 1 | AUS | Australia |
| 2 | ENG | England |
| 3 | CAN | Canada |
| 4 | SCO | Scotland |
| 5 | SOA | South Africa |
| 6 | NZE | New Zealand |
| 7 | KEN | Kenya |
| 8 | IND | India |
| 9 | NIG | Nigeria |
| 10 | WAL | Wales |
| 11 | JAM | Jamaica |
| 12 | NOI | Northern Ireland |
| 13 | UGA | Uganda |
| 14 | TAT | Trinidad and Tobago |
| 15 | MLY | Malaysia |
| 16 | GHA | Ghana |
| 17 | CAM | Cameroon |
| 18 | ZAM | Zambia |
| 19 | NAU | Nauru |
| 20 | PAK | Pakistan |
| 21 | SAM | Samoa |
| 22 | BAH | Bahamas |
| 23 | NAM | Namibia |
| 24 | TAN | Tanzania |
| 25 | CYP | Cyprus |
| 26 | BOT | Botswana |
| 27 | MAU | Mauritius |
| 28 | SRI | Sri Lanka |
| 29 | FIJ | Fiji |
| 30 | SIN | Singapore |
| 31 | MOZ | Mozambique |
| 32 | BAR | Barbados |
| 33 | PNG | Papua New Guinea |
| 34 | SEY | Seychelles |
| 35 | GUY | Guyana |
| 36 | GRE | Grenada |
| 37 | BER | Bermuda |
| 38 | STL | Saint Lucia |
| 39 | IOM | Isle of Man |
| 40 | MLT | Malta |
| 41 | SVG | Saint Vincent and the Grenadines |
| 42 | MWI | Malawi |
| 43 | TON | Tonga |
| 44 | ESW | Eswatini |
| 45 | LES | Lesotho |
| 46 | DOM | Dominica |
| 47 | NFI | Norfolk Island |
| 48 | GUE | Guernsey |
| 49 | JER | Jersey |
| 50 | GAM | The Gambia |
| 51 | BVI | British Virgin Islands |
| 52 | CAI | Cayman Islands |
| 53 | NIU | Niue |
| 54 | KIR | Kiribati |
| 55 | VAN | Vanuatu |
| 56 | SOI | Solomon Islands |
| 57 | SKN | Saint Kitts and Nevis |
| 58 | COI | Cook Islands |
| 59 - 74 | ANG | Anguilla |
| 59 - 74 | ANB | Antigua and Barbuda |
| 59 - 74 | BAN | Bangladesh |
| 59 - 74 | BEL | Belize |
| 59 - 74 | BRU | Brunei |
| 59 - 74 | FAI | Falkland Islands |
| 59 - 74 | GAB | Gabon |
| 59 - 74 | GIB | Gibraltar |
| 59 - 74 | MDV | Maldives |
| 59 - 74 | MON | Montserrat |
| 59 - 74 | RWA | Rwanda |
| 59 - 74 | STH | Saint Helena |
| 59 - 74 | SIL | Sierra Leone |
| 59 - 74 | TOG | Togo |
| 59 - 74 | TCI | Turks and Caicos Islands |
| 59 - 74 | TUV | Tuvalu |

</details>
