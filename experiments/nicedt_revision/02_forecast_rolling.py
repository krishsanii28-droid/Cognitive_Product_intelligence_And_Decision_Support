"""Forecast evaluation (reviewer 3: "forecasting validation beyond three test points"; reviewer 1: XGBoost in Fig. 2).

Part A reproduces Table 3 exactly as compare_existing_vs_proposed.py does (single window = last 3 months,
ensemble weights fitted on the 3 months before the test window).
Part B is a rolling-origin backtest: for each origin, all models are fitted on the months before the origin,
ensemble weights are fitted on the 3 months just before the origin (fit on data before those 3 months),
and every model forecasts the next H=3 months. The origin moves back one month at a time.

Outputs: results/02_forecast_single_window.json, results/02_forecast_rolling.json, results/02_forecast_rolling.csv
"""
import argparse

import numpy as np
import pandas as pd

from common import RESULTS, build_kb, save_json

import forecasting as fc

ap = argparse.ArgumentParser()
ap.add_argument('--windows', type=int, default=6)
ap.add_argument('--horizon', type=int, default=3)
args = ap.parse_args()
H = args.horizon


def mape(pred, actual):
    err = np.abs(np.asarray(pred, float) - actual)
    nz = np.abs(actual) > 1e-9
    return float(np.mean(err[nz] / np.abs(actual[nz])) * 100) if nz.any() else float('nan'), float(np.mean(err))


def prophet(s, h):
    return fc._prophet_forecast(s, h)[0]


def evaluate(train, test):
    """Return {model: (MAPE, MAE)} and weights for one origin."""
    fit, val = train.iloc[:-H], train.iloc[-H:]
    vm = {'Prophet': np.mean(np.abs(prophet(fit, H) - val.values)),
          'XGBoost': np.mean(np.abs(fc._xgb_forecast(fit, H) - val.values))}
    w = {m: 1 / max(v, 1e-9) for m, v in vm.items()}
    tot = sum(w.values())
    w = {m: v / tot for m, v in w.items()}
    preds = {'Linear': fc._linear_forecast(train, len(test)), 'Prophet': prophet(train, len(test)),
             'XGBoost': fc._xgb_forecast(train, len(test))}
    preds['Ensemble'] = w['Prophet'] * preds['Prophet'] + w['XGBoost'] * preds['XGBoost']
    return {m: mape(p, test.values) for m, p in preds.items()}, w


kb, _ = build_kb()
series_all = fc.monthly_series(kb)
names = ('Review volume (demand proxy)', 'Average sentiment')

single = {}
for name in names:
    s = series_all[name].dropna().astype(float)
    res, w = evaluate(s.iloc[:-H], s.iloc[-H:])
    single[name] = {'months': len(s), 'from': f'{s.index.min():%Y-%m}', 'to': f'{s.index.max():%Y-%m}',
                    'test': f'{s.index[-H]:%Y-%m}..{s.index[-1]:%Y-%m}',
                    'MAPE_pct': {m: round(v[0], 1) for m, v in res.items()},
                    'MAE': {m: round(v[1], 4) for m, v in res.items()},
                    'weights': {m: round(v, 2) for m, v in w.items()}}
save_json('02_forecast_single_window.json', single)

rows = []
for name in names:
    s = series_all[name].dropna().astype(float)
    for k in range(args.windows):
        end = len(s) - k  # test window = [end-H, end)
        train, test = s.iloc[:end - H], s.iloc[end - H:end]
        res, w = evaluate(train, test)
        for m, (mp, mae) in res.items():
            rows.append({'series': name, 'window': k + 1, 'origin': f'{test.index[0]:%Y-%m}',
                         'test_end': f'{test.index[-1]:%Y-%m}', 'train_months': len(train), 'model': m,
                         'MAPE_pct': round(mp, 2), 'MAE': round(mae, 4),
                         'w_prophet': round(w['Prophet'], 3), 'w_xgboost': round(w['XGBoost'], 3)})
df = pd.DataFrame(rows)
df.to_csv(f'{RESULTS}/02_forecast_rolling.csv', index=False)
summary = {}
for name in names:
    d = df[df.series == name]
    summary[name] = {
        'windows': int(d.window.nunique()), 'test_points_per_model': int(d.window.nunique() * H),
        'origins': sorted(d.origin.unique().tolist()),
        'MAPE_mean_sd': {m: [round(g.MAPE_pct.mean(), 1), round(g.MAPE_pct.std(ddof=1), 1)] for m, g in d.groupby('model')},
        'MAE_mean': {m: round(g.MAE.mean(), 4) for m, g in d.groupby('model')},
        'best_model_count': d.loc[d.groupby('window').MAPE_pct.idxmin()].model.value_counts().to_dict(),
        'ensemble_beats_prophet': int(sum(d[(d.model == 'Ensemble') & (d.window == w)].MAPE_pct.iloc[0]
                                          < d[(d.model == 'Prophet') & (d.window == w)].MAPE_pct.iloc[0]
                                          for w in d.window.unique())),
    }
save_json('02_forecast_rolling.json', {'horizon_months': H, 'note': 'overlapping 3-month windows, origin moved back 1 month each time',
                                       'summary': summary})
print(df.groupby(['series', 'model']).MAPE_pct.agg(['mean', 'std']).round(1))
