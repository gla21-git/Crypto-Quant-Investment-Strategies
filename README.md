# AI for Quantitative Trading Strategies

> A machine-learning system that forecasts short-horizon (hourly) cryptocurrency
> returns and turns those forecasts into a dollar-neutral, cross-sectional trading
> strategy — evaluated with a leakage-free, walk-forward backtester.

This repository contains the final project for the *AI for Quantitative Trading
Strategies* course. It walks through the full quant research pipeline: from
high-dimensional feature engineering and selection, through linear, non-linear,
deep-learning and ensemble models, to a realistic backtest that accounts for
execution delay and transaction costs.

**Authors:** Etienne Leroy · Guillermo Alejo Alvarez · Alex Casas · Velissarios Tsagkalidis

---

## Highlights
- **Generating features.** Majority of engineered features were provided namelessly by the professor who uses them in his own trading practices. These are not included for privacy reasons. Additional technical features were engineered based on liquidity, momentum, etc.
- **~260 → 47 features.** A hierarchical feature-selection pipeline (Information
  Coefficient, Mutual Information, and **Lasso walk-forward selection**) reduces a
  ~260-feature universe to a compact, high-signal subset.
- **Five modelling approaches**, from a linear baseline to a stacked ensemble.
- **Leakage-free, walk-forward evaluation** with a strictly increasing time index,
  cross-sectional normalization fit on *training data only*, and an explicit
  execution-lag analysis (Sharpe is reported across lags of 0–12 hours, so the
  strategy is judged the way it would actually trade).
- **Dollar-neutral portfolio construction** with leverage scaling and turnover /
  transaction-cost accounting.

---

## Pipeline overview

```
Raw market data (hourly, multi-asset crypto)
        │
        ▼
1. Feature engineering        →  economically-motivated features:
                                 price formation, liquidity, crowded
                                 positioning, volatility regimes, trend
        │
        ▼
2. Feature selection          →  Information Coefficient (Spearman IC),
   (Filtering/)                  Mutual Information, Lasso walk-forward
                                 →  ~47 selected features
        │
        ▼
3. Predictive models          →  ElasticNet · Polymodel (LNLM) ·
   (Models/)                      ElasticNet+XGBoost residuals ·
                                 LSTM · Stacked Ensemble
        │
        ▼
4. Backtest & analytics       →  expected returns → positions
   (support_functions.py)        → PnL, Sharpe, turnover across lags
```

---

## Repository structure

```
.
├── Filtering/                          # Feature-selection research
│   ├── feature_filtering.ipynb         #   IC + Mutual Information screening
│   ├── lasso_filtering.ipynb           #   Lasso walk-forward selection
│   ├── feature_validation.ipynb        #   All features vs. selected (47)
│   ├── lasso_walk_forward_selection.csv#   Selection frequency per feature
│   └── selected_features_lasso_wfo.csv #   Final selected feature list
│
├── Models/                             # Modelling & backtesting
│   ├── Final_notebook.ipynb            #   ⭐ End-to-end report (all 5 models, executed)
│   ├── backtest_backbone.ipynb         #   Non-linear polymodels + XGBoost
│   ├── NN_backtest.ipynb               #   Neural-network experiments (MLPs)
│   └── support_functions.py            #   Backtester: positions, Sharpe, PnL analytics
│
├── results/                            # Cumulative-return backtest plots
├── requirements.txt
└── README.md
```

The single most complete artifact is
[`Models/Final_notebook.ipynb`](Models/Final_notebook.ipynb) — it runs the whole
pipeline end to end with rendered outputs.

---

## Models

| # | Model | Idea |
|---|-------|------|
| 1 | **ElasticNet** | Regularized linear baseline, re-estimated per walk-forward fold. |
| 2 | **Polymodel / LNLM** | ElasticNet linear term + Hermite non-linear mix, inspired by *Artificial Intelligence for Financial Markets: The Polymodel* (Barrau & Douady). |
| 3 | **ElasticNet + XGBoost residuals** | Linear trend captured by ElasticNet, non-linear residual structure modelled by gradient-boosted trees (addressing trees' inability to extrapolate). |
| 4 | **LSTM** | Deep recurrent network for temporal dependence in financial time series. |
| 5 | **Stacked Ensemble** | A Ridge meta-learner optimally combines the base-model signals. |

The `NN_backtest.ipynb` notebook additionally explores a progression of MLP
architectures (basic → batch-norm + dropout → wider network) as deep-learning
baselines.

---

## Results

Cumulative returns are shown across execution lags. **Lag 0** assumes instant
execution; each additional lag delays the trade by one hour. Reporting the full
lag curve is deliberate — it shows how quickly the short-horizon alpha decays and
keeps the evaluation honest.

**Model 4 — LSTM**

![LSTM cumulative returns](results/optim_12len_5ep_32hid_LSTM.png)

**Model 5 — Stacked Ensemble (Ridge meta-learner)**

![Stacked ensemble cumulative returns](results/output.png)

The signal is strongest with immediate execution (lag 0) and decays monotonically
as execution is delayed — behaviour consistent with genuine short-horizon alpha
rather than look-ahead bias. Additional LSTM configuration experiments (sequence
length, hidden size, epochs, batch size) are saved in [`results/`](results/).

> ⚠️ These figures are in-sample / validation-period illustrations of relative
> model behaviour, not live trading claims. Lag-0 Sharpe ratios are inflated by
> the absence of execution delay and costs; the lagged curves are the meaningful
> reference.

---

## Tech stack

`Python` · `pandas` · `NumPy` · `scikit-learn` · `XGBoost` · `statsmodels` ·
`TensorFlow` / `PyTorch` (LSTM) · `Plotly` / `Matplotlib` / `Seaborn`

---

## Getting started

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Open the notebooks
jupyter lab
```

**Note on data.** The raw hourly market data (`Data/`) is not included in this
repository because of its size and licensing — the `.gitignore` excludes it. The
notebooks expect the dataset in a local `Data/` folder. The committed CSVs in
`Filtering/` are the *outputs* of the feature-selection step and are small enough
to keep for reference.

---

## License

Released under the [MIT License](LICENSE).
