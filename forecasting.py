"""Demand forecasting (Prophet + XGBoost) and customer churn prediction (XGBoost)."""
import logging
import warnings

import numpy as np
import pandas as pd

import config

for _name in ('cmdstanpy', 'prophet'):
    logging.getLogger(_name).setLevel(logging.ERROR)
    logging.getLogger(_name).propagate = False
warnings.filterwarnings('ignore', category=FutureWarning)


# ---------------------------------------------------------------------------
# Time-series forecasting
# ---------------------------------------------------------------------------

def _prophet_forecast(series, horizon):
    from prophet import Prophet
    logging.getLogger('cmdstanpy').disabled = True
    df = pd.DataFrame({'ds': series.index, 'y': series.values})
    m = Prophet(yearly_seasonality=len(df) >= 27, weekly_seasonality=False, daily_seasonality=False,
                interval_width=0.8)
    m.fit(df)
    future = m.make_future_dataframe(periods=horizon, freq='MS')
    fc = m.predict(future).tail(horizon)
    return fc['yhat'].values, fc['yhat_lower'].values, fc['yhat_upper'].values


def _xgb_features(values, dates):
    rows = []
    for i in range(3, len(values)):
        rows.append([values[i - 1], values[i - 2], values[i - 3], np.mean(values[i - 3:i]), i, dates[i].month])
    return np.array(rows), np.array(values[3:])


def _xgb_forecast(series, horizon):
    from xgboost import XGBRegressor
    values = list(series.values.astype(float))
    dates = list(series.index)
    X, y = _xgb_features(values, dates)
    # Trees cannot extrapolate a level, so model the month-over-month change instead
    base = X[:, 0]
    model = XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.1, subsample=0.9, random_state=42)
    model.fit(X, y - base)
    preds = []
    for _ in range(horizon):
        i = len(values)
        nxt_date = dates[-1] + pd.DateOffset(months=1)
        feat = np.array([[values[-1], values[-2], values[-3], np.mean(values[-3:]), i, nxt_date.month]])
        pred = values[-1] + float(model.predict(feat)[0])
        values.append(pred)
        dates.append(nxt_date)
        preds.append(pred)
    return np.array(preds)


def _linear_forecast(series, horizon):
    x = np.arange(len(series))
    slope, intercept = np.polyfit(x, series.values.astype(float), 1) if len(series) > 1 else (0.0, series.values[-1])
    return intercept + slope * np.arange(len(series), len(series) + horizon)


def forecast_series(series, name, horizon=None, non_negative=True):
    """Forecast a monthly series with Prophet and XGBoost, backtest both on the last points,
    and return an ensemble weighted by backtest accuracy."""
    horizon = horizon or config.FORECAST_HORIZON
    series = series.dropna().astype(float)
    result = {'name': name, 'history': [{'date': d.strftime('%Y-%m'), 'value': round(float(v), 4)}
                                        for d, v in series.items()],
              'models': {}, 'forecast': [], 'notes': []}
    n = len(series)
    if n < 3:
        result['notes'].append(f'Only {n} period(s) of data; at least 3 are needed to forecast.')
        return result
    future_dates = [series.index[-1] + pd.DateOffset(months=i + 1) for i in range(horizon)]
    holdout = min(3, max(1, n // 4))
    train, test = series.iloc[:-holdout], series.iloc[-holdout:]

    candidates = {}
    if n >= 6:
        candidates['Prophet'] = lambda s, h: _prophet_forecast(s, h)[0]
    if n >= 8:
        candidates['XGBoost'] = _xgb_forecast
    if not candidates:
        candidates['Linear trend'] = _linear_forecast
        result['notes'].append(f'Only {n} periods available; Prophet needs 6+ and XGBoost 8+, so a linear trend was used.')

    preds, maes, mapes = {}, {}, {}
    for model_name, fn in candidates.items():
        try:
            if len(train) >= (6 if model_name == 'Prophet' else 8 if model_name == 'XGBoost' else 2):
                err = np.abs(fn(train, holdout) - test.values)
                maes[model_name] = float(np.mean(err))
                nonzero = np.abs(test.values) > 1e-9
                if nonzero.any():
                    mapes[model_name] = float(np.mean(err[nonzero] / np.abs(test.values[nonzero])) * 100)
            preds[model_name] = fn(series, horizon)
        except Exception as e:  # keep going with the other model
            result['notes'].append(f'{model_name} failed: {e}')
    if not preds:
        preds['Linear trend'] = _linear_forecast(series, horizon)

    lower = upper = None
    if 'Prophet' in preds:
        try:
            _, lower, upper = _prophet_forecast(series, horizon)
        except Exception:
            pass

    # Inverse-MAE weighted ensemble
    weights = {m: 1 / max(maes.get(m, np.nan), 1e-9) if m in maes else 1.0 for m in preds}
    total = sum(weights.values())
    ensemble = sum(preds[m] * weights[m] for m in preds) / total
    if non_negative:
        ensemble = np.maximum(ensemble, 0)

    for m in preds:
        result['models'][m] = {
            'backtest_mae': round(maes[m], 4) if m in maes else None,
            'backtest_mape_pct': round(mapes[m], 2) if m in mapes else None,
            'forecast': [round(float(v), 4) for v in preds[m]],
            'weight': round(weights[m] / total, 3),
        }
    for i, d in enumerate(future_dates):
        result['forecast'].append({
            'date': d.strftime('%Y-%m'), 'value': round(float(ensemble[i]), 4),
            'lower': round(float(lower[i]), 4) if lower is not None else None,
            'upper': round(float(upper[i]), 4) if upper is not None else None,
        })
    last = float(series.iloc[-1])
    result['last_value'] = round(last, 4)
    result['change_pct'] = round((float(ensemble[-1]) - last) / abs(last) * 100, 2) if last else None
    result['holdout_periods'] = holdout
    return result


def monthly_series(kb):
    """Pick the time series available in the knowledge base."""
    out = {}
    if not kb.sales.empty:
        s = kb.sales.set_index('date').sort_index()
        for col, label in (('revenue', 'Revenue'), ('units', 'Units sold'),
                           ('active_customers', 'Active customers'), ('churn', 'Churn rate')):
            if col in s and s[col].notna().sum() >= 3:
                out[label] = s[col]
    if not kb.reviews.empty and kb.reviews['date'].notna().sum() > 0:
        rv = kb.reviews.dropna(subset=['date'])
        last = rv['date'].max()
        if last.day < 25:  # an incomplete final month would look like a demand collapse
            rv = rv[rv['date'] < last.to_period('M').to_timestamp()]
        m = rv.groupby(rv['date'].dt.to_period('M').dt.to_timestamp())
        full = pd.date_range(m.size().index.min(), m.size().index.max(), freq='MS')
        counts = m.size().reindex(full, fill_value=0)
        # Trim sparse early history (keeps forecasting focused on the active period)
        if len(counts) > 36:
            counts = counts.iloc[-36:]
        if len(counts) >= 3:
            out['Review volume (demand proxy)'] = counts
            out['Average sentiment'] = m['sentiment'].mean().reindex(counts.index)
    return out


# ---------------------------------------------------------------------------
# Churn prediction
# ---------------------------------------------------------------------------

def _binary_label(series):
    s = series.copy()
    if s.dtype == object or pd.api.types.is_string_dtype(s.dtype):
        s = s.astype(str).str.lower().map({'yes': 1, 'true': 1, 'y': 1, '1': 1, 'churned': 1,
                                           'no': 0, 'false': 0, 'n': 0, '0': 0, 'stayed': 0, 'active': 0})
    return pd.to_numeric(s, errors='coerce')


def _train_classifier(X, y, feature_names):
    from sklearn.metrics import accuracy_score, roc_auc_score
    from sklearn.model_selection import train_test_split
    from xgboost import XGBClassifier
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    pos = max(y_tr.sum(), 1)
    model = XGBClassifier(n_estimators=250, max_depth=4, learning_rate=0.08, subsample=0.9, colsample_bytree=0.9,
                          scale_pos_weight=(len(y_tr) - pos) / pos, eval_metric='logloss', random_state=42)
    model.fit(X_tr, y_tr)
    prob = model.predict_proba(X_te)[:, 1]
    imp = sorted(zip(feature_names, model.feature_importances_), key=lambda t: -t[1])
    return model, {
        'auc': round(float(roc_auc_score(y_te, prob)), 3) if len(set(y_te)) > 1 else None,
        'accuracy': round(float(accuracy_score(y_te, prob >= 0.5)), 3),
        'test_size': int(len(y_te)),
        'top_drivers': [{'feature': f, 'importance': round(float(v), 3)} for f, v in imp[:8] if v > 0],
    }


def churn_from_labelled(entry, df):
    """Train on a customer dataset that has an explicit churn label."""
    roles = entry['roles']
    y = _binary_label(df[roles['churn']])
    mask = y.notna()
    X = df.loc[mask].drop(columns=[roles['churn']] + [c for r, c in roles.items() if r in ('customer',)])
    num = X.select_dtypes(include='number')
    cats = [c for c in X.columns if c not in num.columns and 1 < X[c].nunique() <= 20]
    X = pd.concat([num, pd.get_dummies(X[cats].astype(str), prefix=cats)], axis=1).astype(float).fillna(0)
    y = y[mask].astype(int)
    if y.nunique() < 2 or len(y) < 40:
        return {'available': False, 'reason': 'Churn label has a single class or fewer than 40 rows.'}
    model, metrics = _train_classifier(X.values, y.values, list(X.columns))
    probs = model.predict_proba(X.values)[:, 1]
    at_risk = df.loc[mask].assign(churn_probability=probs).sort_values('churn_probability', ascending=False)
    id_col = roles.get('customer')
    return {
        'available': True, 'method': f"XGBoost classifier on '{entry['name']}' (label column '{roles['churn']}')",
        'customers': int(len(y)), 'churn_rate': round(float(y.mean()), 4), **metrics,
        'high_risk_customers': int((probs >= 0.5).sum()),
        'top_at_risk': [{'customer': str(r[id_col]) if id_col else str(i), 'probability': round(float(r['churn_probability']), 3)}
                        for i, r in at_risk.head(5).iterrows()],
    }


def churn_from_activity(reviews):
    """Behavioural churn proxy: a customer is 'churned' if they were active before a cutoff date
    and had no activity in the window after it. Features use only pre-cutoff behaviour."""
    rv = reviews.dropna(subset=['date', 'customer'])
    if rv.empty:
        return {'available': False, 'reason': 'Reviews need both customer ids and dates to model churn.'}
    start, end = rv['date'].min(), rv['date'].max()
    span = (end - start).days
    if span < 60:
        return {'available': False, 'reason': f'Review history spans only {span} days; need 60+.'}
    repeat_share = float((rv.groupby('customer').size() >= 2).mean())
    if repeat_share < 0.15:
        return {'available': False, 'reason': f'Only {repeat_share:.0%} of customers appear more than once, so the '
                                               'reviews are not repeat-activity data and churn cannot be inferred from '
                                               'them. Load a customer dataset with a churn column to train the churn model.'}
    window = int(np.clip(span * 0.25, 30, 180))
    cutoff = end - pd.Timedelta(days=window)
    before, after = rv[rv['date'] <= cutoff], rv[rv['date'] > cutoff]
    g = before.groupby('customer')
    feats = pd.DataFrame({
        'reviews': g.size(),
        'avg_rating': g['rating'].mean(),
        'min_rating': g['rating'].min(),
        'avg_sentiment': g['sentiment'].mean(),
        'negative_share': g['sentiment'].apply(lambda s: (s < -0.05).mean()),
        'days_since_last': (cutoff - g['date'].max()).dt.days,
        'tenure_days': (g['date'].max() - g['date'].min()).dt.days,
        'distinct_products': g['product'].nunique(),
    }).fillna(0)
    y = (~feats.index.isin(after['customer'].unique())).astype(int)
    if len(feats) < 50 or y.min() == y.max():
        return {'available': False, 'reason': 'Not enough customers with activity on both sides of the cutoff to model churn.'}
    model, metrics = _train_classifier(feats.values, y, list(feats.columns))
    if metrics['auc'] is not None and metrics['auc'] < 0.6:
        return {'available': False, 'reason': f"A churn model was trained on review activity but its AUC was only "
                                              f"{metrics['auc']} (no better than chance), so its predictions are not used."}
    # Score current customers using their full history
    g_all = rv.groupby('customer')
    current = pd.DataFrame({
        'reviews': g_all.size(), 'avg_rating': g_all['rating'].mean(), 'min_rating': g_all['rating'].min(),
        'avg_sentiment': g_all['sentiment'].mean(),
        'negative_share': g_all['sentiment'].apply(lambda s: (s < -0.05).mean()),
        'days_since_last': (end - g_all['date'].max()).dt.days,
        'tenure_days': (g_all['date'].max() - g_all['date'].min()).dt.days,
        'distinct_products': g_all['product'].nunique(),
    }).fillna(0)
    probs = model.predict_proba(current[feats.columns].values)[:, 1]
    return {
        'available': True,
        'method': (f'XGBoost classifier on behavioural proxy: churned = no activity in the {window} days after '
                   f'{cutoff.date()} (dataset has no explicit churn label)'),
        'customers': int(len(feats)), 'churn_rate': round(float(y.mean()), 4), **metrics,
        'high_risk_customers': int((probs >= 0.5).sum()), 'scored_customers': int(len(current)),
        'top_at_risk': [{'customer': str(c), 'probability': round(float(p), 3)}
                        for c, p in sorted(zip(current.index, probs), key=lambda t: -t[1])[:5]],
    }
