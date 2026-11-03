"""Existing vs proposed forecasting comparison for the report (Section 6.2.2).

Put this file in the project folder (next to forecasting.py) and run:
    python compare_existing_vs_proposed.py
It uses the datasets already loaded in the app (data/registry.json), i.e. the
10,000-review All Beauty sample. It takes about a minute.

Methods compared on the same last-3-month test window:
  Existing 1 - Linear trend   (trend line used in conventional BI dashboards / spreadsheets)
  Existing 2 - Prophet only   (a single off-the-shelf forecasting model)
  Proposed   - Ensemble of Prophet + XGBoost, weighted by inverse MAE

To keep the comparison fair, the ensemble weights are NOT taken from the test
months: they are learned on the 3 months just before the test window
(validation), then every model is refitted on all months before the test
window and scored on the test window.
"""
import numpy as np

import forecasting as fc
import ingest
from knowledge import KnowledgeBase

H = 3  # test window (months)


def scores(pred, actual):
    err = np.abs(np.asarray(pred, dtype=float) - actual)
    mae = float(np.mean(err))
    nz = np.abs(actual) > 1e-9
    mape = float(np.mean(err[nz] / np.abs(actual[nz])) * 100) if nz.any() else float('nan')
    return mae, mape


def prophet(s, h):
    return fc._prophet_forecast(s, h)[0]


kb = KnowledgeBase().build(ingest.load_registry(), progress=lambda m: None)
series_all = fc.monthly_series(kb)

print('\nEXISTING vs PROPOSED - backtest on the last 3 months\n')
for name in ('Review volume (demand proxy)', 'Average sentiment'):
    if name not in series_all:
        continue
    s = series_all[name].dropna().astype(float)
    train, test = s.iloc[:-H], s.iloc[-H:]
    fit, val = train.iloc[:-H], train.iloc[-H:]
    actual = test.values

    # validation step: weights for the proposed ensemble
    vm = {'Prophet': np.mean(np.abs(prophet(fit, H) - val.values)),
          'XGBoost': np.mean(np.abs(fc._xgb_forecast(fit, H) - val.values))}
    w = {m: 1 / max(v, 1e-9) for m, v in vm.items()}
    tot = sum(w.values())
    w = {m: v / tot for m, v in w.items()}

    p_lin = fc._linear_forecast(train, H)
    p_pro = prophet(train, H)
    p_xgb = fc._xgb_forecast(train, H)
    p_ens = w['Prophet'] * p_pro + w['XGBoost'] * p_xgb

    print(f'{name}: {len(s)} months ({s.index.min():%Y-%m} to {s.index.max():%Y-%m}), '
          f'test {test.index.min():%Y-%m} to {test.index.max():%Y-%m}')
    for label, p in (('Existing 1 - Linear trend', p_lin),
                     ('Existing 2 - Prophet only', p_pro),
                     ('(info)     - XGBoost only', p_xgb),
                     ('Proposed   - Ensemble', p_ens)):
        mae, mape = scores(p, actual)
        print(f'  {label:28s} MAPE = {mape:6.1f}%   MAE = {mae:.4f}')
    print(f"  ensemble weights (from validation): Prophet {w['Prophet']:.2f}, XGBoost {w['XGBoost']:.2f}\n")
