"""
Dataset ingestion: load any tabular file (CSV / TSV / JSON / JSONL / Excel), sample large
files, infer what each column means (its "role") and what kind of dataset it is.

Dataset kinds:
    reviews    - customer feedback text (optionally rating, customer, product, date)
    products   - product / competitor catalogue (brand, price, rating, market share)
    sales      - time series of revenue / units / active customers / churn rate
    customers  - one row per customer with a churn label (used to train the churn model)
    trends     - market trends / keywords with volume or impact
    generic    - anything else (still indexed for retrieval and linked into the graph)
"""
import json
import os
import random
import re
import shutil
import threading
import uuid
from datetime import datetime

import numpy as np
import pandas as pd

import config

KINDS = ['reviews', 'products', 'sales', 'customers', 'trends', 'generic']

ROLES = {
    # role: (name patterns, type requirement)
    'text':             ([r'review_?text', r'^text$', r'review', r'comment', r'body', r'feedback', r'content',
                          r'message', r'description', r'summary', r'opinion', r'tweet', r'post'], 'longtext'),
    'title':            ([r'^title$', r'product_?name', r'item_?name', r'^name$', r'headline', r'subject', r'title'],
                         'string'),
    'rating':           ([r'^rating$', r'average_rating', r'avg_rating', r'stars?', r'score', r'overall', r'rating'], 'rating'),
    'rating_count':     ([r'rating_number', r'num_ratings', r'ratings_count', r'review_count', r'reviews_count',
                          r'n_reviews', r'num_reviews', r'votes'], 'numeric'),
    'date':             ([r'^date$', r'timestamp', r'datetime', r'date', r'time', r'created', r'month', r'period',
                          r'week', r'day', r'year', r'posted', r'published', r'_at$', r'_on$'], 'date'),
    'customer':         ([r'customer_?id', r'user_?id', r'client_?id', r'customer', r'user', r'author', r'reviewer',
                          r'client', r'account', r'member'], 'id'),
    'product':          ([r'^asin$', r'product_?id', r'item_?id', r'product_?code', r'item_?code', r'^sku$', r'product',
                          r'asin', r'item', r'sku', r'model'], 'id'),
    'brand':            ([r'^brand$', r'competitor', r'store', r'company', r'manufacturer', r'vendor', r'seller',
                          r'maker', r'brand', r'organization'], 'string'),
    'price':            ([r'^price$', r'price', r'cost', r'mrp', r'monthly_charges'], 'numeric'),
    'category':         ([r'^feature$', r'aspect', r'categories', r'category', r'main_feature', r'feature', r'topic',
                          r'segment', r'department'], 'category'),
    'sentiment':        ([r'sentiment', r'polarity'], 'numeric'),
    'revenue':          ([r'revenue', r'sales', r'income', r'gmv', r'turnover', r'amount'], 'numeric'),
    'units':            ([r'units_sold', r'units', r'quantity', r'qty', r'orders', r'demand'], 'numeric'),
    'churn':            ([r'churn', r'attrition', r'exited', r'cancel', r'left'], 'churn'),
    'active_customers': ([r'active_customers', r'active_users', r'subscribers', r'active'], 'numeric'),
    'market_share':     ([r'market_share', r'share'], 'numeric'),
    'trend':            ([r'^trend$', r'trend', r'keyword', r'hashtag', r'term', r'query', r'topic'], 'string'),
    'keywords':         ([r'keywords', r'tags', r'hashtags'], 'any'),
    'volume':           ([r'volume', r'mentions', r'searches', r'interest', r'frequency', r'count'], 'numeric'),
    'impact':           ([r'impact', r'importance', r'weight', r'priority'], 'numeric'),
}

_registry_lock = threading.RLock()


def is_text_dtype(series):
    """True for object or pandas string columns (pandas 3 uses StringDtype for text)."""
    return series.dtype == object or pd.api.types.is_string_dtype(series.dtype)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

def load_registry():
    with _registry_lock:
        if not os.path.exists(config.REGISTRY_PATH):
            return []
        with open(config.REGISTRY_PATH, 'r', encoding='utf-8') as f:
            return json.load(f)


def save_registry(entries):
    with _registry_lock:
        tmp = config.REGISTRY_PATH + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(entries, f, indent=2, default=str)
        os.replace(tmp, config.REGISTRY_PATH)


def update_entry(ds_id, **changes):
    with _registry_lock:
        entries = load_registry()
        for e in entries:
            if e['id'] == ds_id:
                e.update(changes)
        save_registry(entries)


def get_entry(ds_id):
    return next((e for e in load_registry() if e['id'] == ds_id), None)


def register_file(path, original_name=None, copy=True):
    """Add a file to the registry (status 'pending'; it is parsed by the next build)."""
    ds_id = uuid.uuid4().hex[:10]
    name = original_name or os.path.basename(path)
    if copy:
        dest = os.path.join(config.UPLOAD_DIR, f"{ds_id}_{re.sub(r'[^A-Za-z0-9._-]', '_', name)}")
        if os.path.abspath(path) != os.path.abspath(dest):
            shutil.copyfile(path, dest)
        path = dest
    entry = {
        'id': ds_id, 'name': name, 'source_path': os.path.abspath(path), 'status': 'pending',
        'kind': None, 'roles': {}, 'rows': 0, 'total_rows': 0, 'columns': [], 'error': None,
        'user_override': False, 'added': datetime.now().isoformat(timespec='seconds'),
    }
    with _registry_lock:
        entries = load_registry()
        entries.append(entry)
        save_registry(entries)
    return entry


def remove_dataset(ds_id):
    with _registry_lock:
        entries = load_registry()
        entry = next((e for e in entries if e['id'] == ds_id), None)
        if not entry:
            return False
        save_registry([e for e in entries if e['id'] != ds_id])
    for p in [processed_path(ds_id)]:
        if os.path.exists(p):
            os.remove(p)
    for fname in os.listdir(config.CACHE_DIR):
        if fname.startswith(ds_id + '_'):
            os.remove(os.path.join(config.CACHE_DIR, fname))
    if entry['source_path'].startswith(os.path.abspath(config.UPLOAD_DIR)) and os.path.exists(entry['source_path']):
        os.remove(entry['source_path'])
    return True


def processed_path(ds_id):
    return os.path.join(config.PROCESSED_DIR, f'{ds_id}.pkl')


def load_frame(ds_id):
    return pd.read_pickle(processed_path(ds_id))


# ---------------------------------------------------------------------------
# File reading with sampling
# ---------------------------------------------------------------------------

def _sniff_format(path):
    lower = path.lower()
    if lower.endswith(('.xlsx', '.xls')):
        return 'excel'
    if lower.endswith('.tsv'):
        return 'tsv'
    if lower.endswith('.csv'):
        return 'csv'
    # JSON / JSONL (also files with odd extensions such as "data.jsonl 2"): look at the content
    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        head = f.read(4096).lstrip()
    if head.startswith('['):
        return 'json'
    if head.startswith('{'):
        first_line = head.split('\n', 1)[0].strip()
        try:
            json.loads(first_line)
            return 'jsonl'
        except ValueError:
            return 'json'
    if '\t' in head.split('\n', 1)[0]:
        return 'tsv'
    return 'csv'


def _key_like(col):
    return bool(re.search(r'(^|_)(id|asin|sku|code|key|product|item|parent_asin)($|_)', str(col).lower()))


def _row_is_preferred(row, preferred_keys):
    if not preferred_keys:
        return False
    for k, v in row.items():
        if _key_like(k) and isinstance(v, (str, int)) and str(v) in preferred_keys:
            return True
    return False


def _sample_records(record_iter, max_rows, preferred_keys):
    """Keep every 'preferred' record (one that joins with already-loaded datasets) up to max_rows,
    then fill the remaining slots with a uniform reservoir sample of the rest."""
    preferred, reservoir, seen_other, total = [], [], 0, 0
    rng = random.Random(42)
    for rec in record_iter:
        total += 1
        if len(preferred) < max_rows and _row_is_preferred(rec, preferred_keys):
            preferred.append(rec)
            continue
        seen_other += 1
        if len(reservoir) < max_rows:
            reservoir.append(rec)
        else:
            j = rng.randint(0, seen_other - 1)
            if j < max_rows:
                reservoir[j] = rec
    room = max(0, max_rows - len(preferred))
    return preferred + reservoir[:room], total


def _iter_jsonl(path):
    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except ValueError:
                    continue


def read_any(path, max_rows=None, preferred_keys=None):
    """Read a file into a DataFrame, sampling to max_rows. Returns (df, total_rows)."""
    max_rows = max_rows or config.MAX_ROWS
    fmt = _sniff_format(path)
    if fmt == 'jsonl':
        records, total = _sample_records(_iter_jsonl(path), max_rows, preferred_keys)
        df = pd.DataFrame.from_records(records)
    elif fmt == 'json':
        with open(path, 'r', encoding='utf-8', errors='replace') as f:
            data = json.load(f)
        if isinstance(data, dict):
            # {"items": [...]} or {"col": [...]} shapes
            list_vals = [v for v in data.values() if isinstance(v, list)]
            if len(list_vals) == 1 and list_vals[0] and isinstance(list_vals[0][0], dict):
                data = list_vals[0]
            else:
                data = pd.DataFrame(data).to_dict('records')
        records, total = _sample_records(iter(data), max_rows, preferred_keys)
        df = pd.json_normalize(records, max_level=1) if records else pd.DataFrame()
    elif fmt == 'excel':
        df = pd.read_excel(path)
        total = len(df)
        if total > max_rows:
            df = df.sample(max_rows, random_state=42)
    else:
        sep = '\t' if fmt == 'tsv' else None
        chunks = pd.read_csv(path, sep=sep, engine='python', chunksize=50000, on_bad_lines='skip',
                             encoding_errors='replace')
        records_iter = (row for chunk in chunks for row in chunk.to_dict('records'))
        records, total = _sample_records(records_iter, max_rows, preferred_keys)
        df = pd.DataFrame.from_records(records)
    return _clean_frame(df), total


def _clean_frame(df):
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    drop = []
    for col in df.columns:
        s = df[col]
        if is_text_dtype(s):
            sample = s.dropna().head(200)
            if len(sample) and sample.map(lambda v: isinstance(v, (list, tuple))).mean() > 0.5:
                # Lists of scalars become a joined string; lists of objects (images, videos...) are dropped
                if sample.map(lambda v: isinstance(v, (list, tuple)) and any(isinstance(x, dict) for x in v)).any():
                    drop.append(col)
                    continue
                df[col] = s.map(lambda v: ', '.join(map(str, v)) if isinstance(v, (list, tuple)) else v)
            elif len(sample) and sample.map(lambda v: isinstance(v, dict)).mean() > 0.5:
                df[col] = s.map(lambda v: '; '.join(f'{k}: {x}' for k, x in v.items()) if isinstance(v, dict) else v)
        if df[col].isna().all():
            drop.append(col)
    df = df.drop(columns=drop)
    for col in df.columns:
        if is_text_dtype(df[col]):
            df[col] = df[col].map(lambda v: v.strip() if isinstance(v, str) else v)
            df[col] = df[col].replace('', np.nan)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Schema inference
# ---------------------------------------------------------------------------

def parse_dates(series):
    """Parse a column into datetimes (handles ISO strings, 'YYYY-MM', epoch seconds / milliseconds)."""
    s = series.dropna()
    if s.empty:
        return pd.to_datetime(series, errors='coerce')
    if pd.api.types.is_numeric_dtype(series):
        med = float(s.median())
        if med > 1e11:
            return pd.to_datetime(series, unit='ms', errors='coerce')
        if med > 1e8:
            return pd.to_datetime(series, unit='s', errors='coerce')
        if 1900 <= med <= 2100:
            return pd.to_datetime(series.astype('Int64').astype(str), format='%Y', errors='coerce')
        return pd.Series(pd.NaT, index=series.index)
    out = pd.to_datetime(series.astype(str).where(series.notna()), errors='coerce', format='mixed', utc=True)
    return out.dt.tz_localize(None)


def _type_ok(series, req):
    s = series.dropna()
    if s.empty:
        return False
    numeric = pd.to_numeric(s, errors='coerce')
    num_ratio = numeric.notna().mean()
    if req == 'any':
        return True
    if req == 'numeric':
        return num_ratio > 0.9
    if req == 'rating':
        return num_ratio > 0.9 and numeric.min() >= 0 and numeric.max() <= 10
    if req == 'churn':
        if num_ratio > 0.9:
            return numeric.min() >= 0 and numeric.max() <= 1
        vals = set(s.astype(str).str.lower().unique())
        return len(vals) <= 2 and vals <= {'yes', 'no', 'true', 'false', 'y', 'n', '1', '0', 'churned', 'stayed', 'active'}
    if req == 'date':
        parsed = parse_dates(s.head(500))
        return parsed.notna().mean() > 0.8 and parsed.dt.year.between(1970, 2100).mean() > 0.8
    if req == 'id':
        return (is_text_dtype(s) or pd.api.types.is_integer_dtype(s)) and s.nunique() > 1
    strings = s.astype(str)
    if req == 'longtext':
        return is_text_dtype(s) and strings.str.len().mean() >= 20 and strings.str.contains(' ').mean() > 0.5
    if req == 'string':
        return is_text_dtype(s) and num_ratio < 0.5
    if req == 'category':
        return is_text_dtype(s) and num_ratio < 0.5 and s.nunique() <= max(60, 0.2 * len(s))
    return False


def _name_score(col, patterns):
    name = str(col).lower()
    best = 0.0
    for i, pat in enumerate(patterns):
        m = re.search(pat, name)
        if m:
            # Longer, earlier and exact matches score higher
            score = len(m.group(0)) / max(len(name), 1) + (1.0 if m.group(0) == name else 0) + (len(patterns) - i) * 0.01
            best = max(best, score)
    return best


def infer_roles(df):
    candidates = []
    for col in df.columns:
        for role, (patterns, req) in ROLES.items():
            score = _name_score(col, patterns)
            if score > 0 and _type_ok(df[col], req):
                candidates.append((score, role, col))
    candidates.sort(reverse=True)
    roles, used = {}, set()
    for score, role, col in candidates:
        if role in roles or col in used:
            continue
        roles[role] = col
        used.add(col)
    # Fallback text column: the longest free-text column not already assigned
    if 'text' not in roles:
        best, best_len = None, 0
        for col in df.columns:
            if col in used or not is_text_dtype(df[col]):
                continue
            if _type_ok(df[col], 'longtext'):
                avg = df[col].dropna().astype(str).str.len().mean()
                if avg > best_len and avg >= 40:
                    best, best_len = col, avg
        if best:
            roles['text'] = best
    return roles


def infer_kind(df, roles):
    n = max(len(df), 1)
    has = lambda *r: all(x in roles for x in r)
    churn_binary = 'churn' in roles and pd.to_numeric(df[roles['churn']], errors='coerce').dropna().isin([0, 1]).mean() > 0.95 \
        if 'churn' in roles and _type_ok(df[roles['churn']], 'numeric') else 'churn' in roles
    if 'churn' in roles and churn_binary and not has('date') and n >= 20:
        return 'customers'
    if has('date') and any(r in roles for r in ('revenue', 'units', 'active_customers', 'churn')) and 'text' not in roles:
        return 'sales'
    if any(r in roles for r in ('trend', 'keywords')) and any(r in roles for r in ('volume', 'impact', 'date')) and 'text' not in roles:
        return 'trends'
    product_unique = has('product') and df[roles['product']].nunique() / n > 0.9
    if (product_unique or has('brand')) and any(r in roles for r in ('price', 'rating_count', 'market_share', 'rating')) \
            and 'customer' not in roles and ('text' not in roles or product_unique):
        return 'products'
    if 'text' in roles:
        return 'reviews'
    if has('customer', 'churn'):
        return 'customers'
    return 'generic'


def ingest_entry(entry, preferred_keys=None):
    """Parse one registered file into a processed DataFrame and detect its schema."""
    df, total = read_any(entry['source_path'], preferred_keys=preferred_keys)
    if df.empty:
        raise ValueError('The file contains no rows that could be parsed.')
    roles = entry['roles'] if entry.get('user_override') and entry.get('roles') else infer_roles(df)
    roles = {r: c for r, c in roles.items() if c in df.columns}
    kind = entry['kind'] if entry.get('user_override') and entry.get('kind') else infer_kind(df, roles)
    df.to_pickle(processed_path(entry['id']))
    update_entry(entry['id'], status='ready', kind=kind, roles=roles, rows=len(df), total_rows=total,
                 columns=list(map(str, df.columns)), error=None)
    return df


def collect_key_values(exclude_id=None, limit=500000):
    """Values of key-like columns across processed datasets (used to keep joinable rows when sampling)."""
    keys = set()
    for e in load_registry():
        if e['id'] == exclude_id or e['status'] != 'ready' or not os.path.exists(processed_path(e['id'])):
            continue
        df = load_frame(e['id'])
        for col in df.columns:
            if _key_like(col) and is_text_dtype(df[col]):
                keys.update(df[col].dropna().astype(str).unique().tolist())
                if len(keys) > limit:
                    return keys
    return keys


def apply_override(ds_id, kind=None, roles=None):
    """User correction of the detected kind / column roles."""
    entry = get_entry(ds_id)
    if not entry:
        raise KeyError(ds_id)
    if kind and kind not in KINDS:
        raise ValueError(f'Unknown kind {kind}')
    if roles is not None:
        bad = [c for c in roles.values() if c and c not in entry['columns']]
        if bad:
            raise ValueError(f'Unknown columns: {bad}')
        roles = {r: c for r, c in roles.items() if c and r in ROLES}
    update_entry(ds_id, kind=kind or entry['kind'], roles=roles if roles is not None else entry['roles'],
                 user_override=True)
