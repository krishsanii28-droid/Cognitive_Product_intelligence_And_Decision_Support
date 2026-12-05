"""
Question-aware chart planning.

Each agent's analyze() returns the same overview charts whatever the question. The ChartPlanner
builds charts for the question instead: it reads the question's intent (time series, forecast,
comparison, sentiment, rating, price) and its focus (the brands, features and products named in the
question or linked by GraphRAG retrieval), then computes the charts from the knowledge base.

Every value comes from the loaded data (kb.reviews / kb.products / the agents' analyses); groups
with too little data are dropped rather than estimated. Each chart carries a `subtitle` saying what
it is filtered to and how many records it is based on.
"""
import re

import numpy as np
import pandas as pd

import forecasting

MIN_GROUP = 3        # minimum reviews behind any bar / point
POS, NEG = 0.05, -0.05   # a review counts as positive / negative beyond these sentiment scores
MAX_CHARTS = 4

INTENTS = {
    'forecast': ['forecast', 'predict', 'projection', 'next month', 'next quarter', 'next year', 'future',
                 'outlook', 'will ', 'expected'],
    'time': ['trend', 'over time', 'monthly', 'per month', 'history', 'historical', 'rising', 'falling', 'growing',
             'declin', 'momentum', 'change', 'since', 'evolv', 'timeline', 'recent', 'lately', 'last year',
             'this year', 'season'],
    'compare': ['compare', 'comparison', ' vs', 'versus', 'competitor', 'compet', 'rival', 'benchmark', 'against',
                'better than', 'worse than', 'market share', 'position', 'leader', 'which brand'],
    'sentiment': ['sentiment', 'complain', 'complaint', 'pain', 'problem', 'issue', 'like', 'dislike', 'praise',
                  'love', 'hate', 'feedback', 'review', 'happy', 'unhappy', 'quality', 'feature', 'strength',
                  'weakness'],
    'rating': ['rating', 'stars', 'star ', 'rated', 'score'],
    'price': ['price', 'pricing', 'cheap', 'expensive', 'cost', 'value for money', 'afford', 'premium'],
    'churn': ['churn', 'retention', 'retain', 'attrition'],
    'recommend': ['recommend', 'should', 'priorit', 'action', 'strategy', 'roadmap', 'next step', 'improve'],
}


def detect_intents(question):
    q = ' ' + question.lower() + ' '
    return {k for k, words in INTENTS.items() if any(w in q for w in words)}


def _r(x, n=3):
    return None if x is None or pd.isna(x) else round(float(x), n)


def feelings(df, by):
    """% positive / % negative reviews and the review count per group."""
    d = df.assign(_p=(df['sentiment'] > POS).astype(float), _n=(df['sentiment'] < NEG).astype(float))
    g = d.groupby(by).agg(pos=('_p', 'mean'), neg=('_n', 'mean'), size=('_p', 'size'))
    return g


def feeling_spec(title, labels, g, subtitle, highlight=None, topic_axis=False):
    """Stacked bar: how many reviews in each group are positive, neutral, negative (in %)."""
    pos = [round(float(x) * 100, 1) for x in g['pos']]
    neg = [round(float(x) * 100, 1) for x in g['neg']]
    return {'type': 'bar', 'horizontal': True, 'stacked': True, 'percent': True, 'title': title,
            'labels': labels, 'counts': [int(x) for x in g['size']], 'highlight': highlight, 'topic_axis': topic_axis,
            'datasets': [{'label': 'Positive', 'color': '#10b981', 'data': pos},
                         {'label': 'Neutral', 'color': '#64748b', 'data': [round(100 - a - b, 1) for a, b in zip(pos, neg)]},
                         {'label': 'Negative', 'color': '#ef4444', 'data': neg}],
            'subtitle': subtitle, 'source': 'question'}


def _short(label, n=40):
    label = str(label)
    return label if len(label) <= n else label[:n - 1] + '…'


class ChartPlanner:
    def __init__(self, kb):
        self.kb = kb
        self._fc_cache = {}

    # -- focus ---------------------------------------------------------------
    def focus(self, question, rag, settings):
        """Brands / features / products the question is about.

        Named entities (exact mentions in the question) come first; entities linked by semantic
        similarity and the brands / features of the retrieved snippets fill in when nothing is named."""
        kg = self.kb.graph
        rv = self.kb.reviews
        topics = set(rv['topic'].dropna().unique()) if not rv.empty and 'topic' in rv else set()
        review_brands = set(rv['brand'].dropna().unique()) if not rv.empty else set()
        named = {'Brand': [], 'Feature': [], 'Product': [], 'Trend': []}
        linked = {'Brand': [], 'Feature': []}
        for e in rag.get('seed_entities', []):
            if e['type'] not in named:
                continue
            if e['how'] == 'named in question':
                named[e['type']].append(e['label'])
            elif e['type'] in linked:
                score = float(re.findall(r'[\d.]+', e['how'])[0]) if re.findall(r'[\d.]+', e['how']) else 0
                if score >= 0.45:
                    linked[e['type']].append(e['label'])
        # A named product implies its brand
        for e in rag.get('seed_entities', []):
            if e['type'] == 'Product' and e['how'] == 'named in question':
                for nb, rel, dr in kg.neighbors(e['id'], rel='OFFERED_BY'):
                    if dr == 'out':
                        named['Brand'].append(kg.node(nb)['label'])
        snip_feats = pd.Series([s['meta'].get('feature') for s in rag.get('snippets', [])]).dropna()

        features = [f for f in dict.fromkeys(named['Feature'] + self._feature_terms(question, topics)) if f in topics]
        feature_basis = 'named in your question' if features else None
        if not features:
            features = [f for f in dict.fromkeys(linked['Feature']) if f in topics][:3]
            feature_basis = 'linked to your question by the knowledge graph' if features else None
        if not features and len(snip_feats):
            features = [f for f, c in snip_feats.value_counts().items() if f in topics and c >= 2][:3]
            feature_basis = 'mentioned by the retrieved evidence' if features else None

        brands = list(dict.fromkeys(named['Brand']))
        # Spelling variants of a named brand that the graph also holds ("Rimmel" -> "Rimmel London")
        for e in rag.get('seed_entities', []):
            lab = e['label'].lower()
            if e['type'] == 'Brand' and e['label'] not in brands and any(
                    re.search(r'\b' + re.escape(b.lower()) + r'\b', lab) for b in named['Brand']):
                brands.append(e['label'])
        brand_basis = 'named in your question' if brands else None
        return {'brands': brands, 'brand_basis': brand_basis, 'features': features, 'feature_basis': feature_basis,
                'products': named['Product'], 'trends': named['Trend'], 'focus_brand': settings.get('focus_brand'),
                'review_brands': review_brands}

    def _feature_terms(self, question, topics):
        """Review groups whose name or keywords appear in the question. A group named "Scent & Fragrance"
        (keywords scent, smell, soap) is named by "scent"; the keywords count less the later they rank."""
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
        words = set(re.findall(r'[a-z]{3,}', question.lower())) - ENGLISH_STOP_WORDS
        words |= {w[:-2] for w in words if w.endswith('es')} | {w[:-1] for w in words if w.endswith('s')}
        info = getattr(self.kb, 'topic_info', {}) or {}
        scores = {}
        for t in topics:
            name_words = set(re.findall(r'[a-z]{3,}', str(t).lower())) - ENGLISH_STOP_WORDS
            terms = [x.lower() for x in (info.get(t, {}).get('terms') or
                                         [x.strip() for x in re.split(r'[/,|]', str(t)) if x.strip()])]
            score = sum(1.0 for w in name_words if w in words)
            score += sum(1.0 / (i + 1) for i, term in enumerate(terms) if term in words and term not in name_words)
            if score:
                scores[t] = score
        if not scores:
            return []
        best = max(scores.values())
        return [t for t, s in sorted(scores.items(), key=lambda kv: -kv[1]) if s >= best * 0.99][:3]

    def _subset(self, brands=None, features=None):
        rv = self.kb.reviews
        if rv.empty:
            return rv
        if brands:
            rv = rv[rv['brand'].isin(brands)]
        if features:
            rv = rv[rv['topic'].isin(features)]
        return rv

    @staticmethod
    def _scope(brands, features):
        bits = []
        if brands:
            bits.append(', '.join(brands))
        if features:
            bits.append('feature ' + ', '.join(f"'{_short(f, 30)}'" for f in features))
        return ' · '.join(bits)

    # -- chart builders ---------------------------------------------------------
    def feature_sentiment(self, focus, limit=10):
        rv = self._subset(brands=focus['brands'][:1] if len(focus['brands']) == 1 else None)
        if rv.empty:
            return None
        g = feelings(rv, 'topic')
        g = g[g['size'] >= MIN_GROUP]
        if g.empty:
            return None
        chosen = [f for f in focus['features'] if f in g.index]
        rest = g.drop(index=chosen).sort_values('size', ascending=False).index.tolist()
        order = chosen + rest[:max(0, limit - len(chosen))]
        g = g.loc[order]
        scope = focus['brands'][0] if len(focus['brands']) == 1 else 'all brands'
        sub = f"{scope} · {int(g['size'].sum()):,} reviews · click a bar to read typical reviews"
        if chosen:
            sub += f" · highlighted: topics {focus['feature_basis']}"
        return feeling_spec(f'How customers feel about each topic ({scope})', [str(i) for i in g.index], g, sub,
                            highlight=[i in chosen for i in g.index], topic_axis=True)

    def brand_metric(self, brands, metric='rating'):
        """Brands side by side on review rating / sentiment, or on catalogue rating when the reviews
        hold too few of them."""
        rv = self.kb.reviews
        if not brands:
            return None
        g = pd.DataFrame()
        if not rv.empty:
            sub = rv[rv['brand'].isin(brands)]
            col = 'rating' if metric == 'rating' and sub['rating'].notna().any() else 'sentiment'
            if col == 'sentiment':
                g = feelings(sub.dropna(subset=['brand']), 'brand')
                g = g[g['size'] >= MIN_GROUP].reindex([b for b in brands if b in g.index]).dropna()
                if len(g) >= 2:
                    return feeling_spec('How customers feel about each brand', list(g.index), g,
                                        f"{len(g)} brands · {int(g['size'].sum()):,} reviews")
                return self.brand_catalogue(brands) or None
            g = sub.dropna(subset=[col]).groupby('brand')[col].agg(['mean', 'size'])
            g = g[g['size'] >= MIN_GROUP].reindex([b for b in brands if b in g.index]).dropna()
        if len(g) < 2:
            return self.brand_catalogue(brands) or None
        return {'type': 'bar', 'title': 'Average review rating by brand (out of 5 stars)',
                'labels': list(g.index), 'counts': [int(x) for x in g['size']],
                'datasets': [{'label': 'Avg stars', 'data': [_r(x, 2) for x in g['mean']]}],
                'subtitle': f"{len(g)} brands · {int(g['size'].sum()):,} reviews", 'source': 'question'}

    def brand_catalogue(self, brands):
        pr = self.kb.products
        if pr.empty:
            return None
        sub = pr[pr['brand'].isin(brands)].dropna(subset=['rating'])
        g = sub.groupby('brand').agg(rating=('rating', 'mean'), n=('pid', 'size'),
                                     ratings=('rating_count', 'sum'))
        g = g.reindex([b for b in brands if b in g.index])
        if len(g) < 2:
            return None
        return {'type': 'bar', 'title': 'Average catalogue rating by brand', 'labels': list(g.index),
                'counts': [int(x) for x in g['n']], 'count_label': 'products',
                'datasets': [{'label': 'Avg product rating', 'data': [_r(x, 2) for x in g['rating']]}],
                'subtitle': f"{int(g['n'].sum()):,} catalogue products · "
                            f"{int(g['ratings'].sum()):,} customer ratings behind them (too few reviews to compare)",
                'source': 'question'}

    def brand_feature_matrix(self, brands, features):
        rv = self.kb.reviews
        if rv.empty or not brands or not features:
            return None
        sub = rv[rv['brand'].isin(brands) & rv['topic'].isin(features)]
        g = feelings(sub, ['topic', 'brand'])
        g = g[g['size'] >= MIN_GROUP]
        present = [b for b in brands if b in g.index.get_level_values('brand')]
        feats = [f for f in features if f in g.index.get_level_values('topic')]
        if len(present) < 2 or not feats:
            return None
        if len(feats) == 1:
            f = feats[0]
            rows = g.xs(f, level='topic').reindex([b for b in present if (f, b) in g.index])
            return feeling_spec(f"How customers feel about '{_short(f, 40)}', by brand", list(rows.index), rows,
                                f"{int(rows['size'].sum()):,} reviews on this topic · brands with <{MIN_GROUP} "
                                f"such reviews omitted")
        datasets, counts = [], []
        for b in present:
            datasets.append({'label': b, 'data': [round(float(g.loc[(f, b), 'pos']) * 100, 1) if (f, b) in g.index
                                                  else None for f in feats]})
            counts.append([int(g.loc[(f, b), 'size']) if (f, b) in g.index else 0 for f in feats])
        return {'type': 'bar', 'grouped': True, 'percent': True, 'topic_axis': True,
                'title': '% positive reviews on ' + ', '.join(f"'{_short(f, 28)}'" for f in feats) + ', by brand',
                'labels': feats, 'datasets': datasets, 'counts': counts,
                'subtitle': f"{int(g['size'].sum()):,} reviews · brand-topic pairs with <{MIN_GROUP} reviews left blank",
                'source': 'question'}

    def price_vs_rating(self, brands):
        pr = self.kb.products
        if pr.empty or not brands:
            return None
        sub = pr[pr['brand'].isin(brands)].dropna(subset=['price', 'rating'])
        g = sub.groupby('brand').agg(price=('price', 'mean'), rating=('rating', 'mean'), n=('pid', 'size'))
        g = g.reindex([b for b in brands if b in g.index])
        if len(g) < 2:
            return None
        return {'type': 'bubble', 'title': 'Price vs rating (bubble = number of products)',
                'datasets': [{'label': b, 'data': [{'x': _r(r['price'], 2), 'y': _r(r['rating'], 2),
                                                    'r': 4 + min(22, float(np.sqrt(r['n'])) * 3)}]}
                             for b, r in g.iterrows()],
                'x_label': 'Average price', 'y_label': 'Average product rating',
                'subtitle': f"{int(g['n'].sum()):,} catalogue products with price and rating", 'source': 'question'}

    @staticmethod
    def _period(counts_per_month):
        """Monthly buckets, or quarterly when months are too sparse to read."""
        return 'Q' if counts_per_month < 5 else 'M'

    def time_series(self, focus):
        rv = self.kb.reviews
        if rv.empty or rv['date'].notna().sum() < 20:
            return []
        dated = rv.dropna(subset=['date'])
        last = dated['date'].max()
        dated = dated[dated['date'] > last - pd.DateOffset(months=36)]
        out = []
        brands, features = focus['brands'], focus['features']
        base = dated[dated['brand'].isin(brands)] if len(brands) == 1 else dated
        scope = brands[0] if len(brands) == 1 else 'all brands'
        if features:
            months = base['date'].dt.to_period('M').nunique() or 1
            freq = self._period(len(base) / months)
            per = base['date'].dt.to_period(freq)
            total = base.groupby(per).size()
            total = total[total >= MIN_GROUP]
            if len(total) >= 3:
                datasets = []
                for f in features[:4]:
                    cnt = base[base['topic'] == f].groupby(per[base['topic'] == f]).size().reindex(total.index, fill_value=0)
                    datasets.append({'label': _short(f, 40), 'data': [_r(c / t * 100, 1) for c, t in zip(cnt, total)]})
                out.append({'type': 'line', 'title': f"% of all reviews that are about this topic ({scope})",
                            'labels': [str(p) for p in total.index], 'datasets': datasets, 'multi': True, 'percent': True,
                            'counts': [int(t) for t in total],
                            'subtitle': f"{'Quarterly' if freq == 'Q' else 'Monthly'} · {int(total.sum()):,} reviews · "
                                        f"topics {focus['feature_basis']}", 'source': 'question'})
                sent = []
                for f in features[:4]:
                    s = base[base['topic'] == f]
                    g = feelings(s, per[base['topic'] == f]).reindex(total.index)
                    sent.append({'label': _short(f, 40),
                                 'data': [_r(p_ * 100, 1) if n >= MIN_GROUP else None
                                          for p_, n in zip(g['pos'], g['size'].fillna(0))]})
                if any(v is not None for d in sent for v in d['data']):
                    out.append({'type': 'line', 'title': f'% positive reviews on this topic over time ({scope})',
                                'multi': True, 'percent': True,
                                'labels': [str(p) for p in total.index], 'datasets': sent,
                                'subtitle': f"Per {'quarter' if freq == 'Q' else 'month'}; "
                                            f"periods with <{MIN_GROUP} reviews on a topic left blank",
                                'source': 'question'})
        elif len(brands) >= 2:
            sub = dated[dated['brand'].isin(brands)]
            months = sub['date'].dt.to_period('M').nunique() or 1
            freq = self._period(len(sub) / months / len(brands))
            per = sub['date'].dt.to_period(freq)
            g = sub.groupby([per, 'brand']).size().unstack(fill_value=0)
            if len(g) >= 3:
                out.append({'type': 'line', 'multi': True, 'title': 'Review volume by brand over time',
                            'labels': [str(p) for p in g.index],
                            'datasets': [{'label': b, 'data': [int(v) for v in g[b]]} for b in brands if b in g],
                            'subtitle': f"{'Quarterly' if freq == 'Q' else 'Monthly'} · {len(sub):,} reviews",
                            'source': 'question'})
        else:
            months = base['date'].dt.to_period('M').nunique() or 1
            freq = self._period(len(base) / months)
            per = base['date'].dt.to_period(freq)
            g = feelings(base, per)
            g = g[g['size'] >= MIN_GROUP]
            if len(g) >= 3:
                out.append({'type': 'line', 'multi': True, 'title': f'Number of reviews and % positive over time ({scope})',
                            'labels': [str(p) for p in g.index], 'dual_axis': True,
                            'datasets': [{'label': 'Reviews', 'data': [int(x) for x in g['size']]},
                                         {'label': '% positive', 'data': [_r(x * 100, 1) for x in g['pos']], 'axis': 'y1'}],
                            'subtitle': f"{'Quarterly' if freq == 'Q' else 'Monthly'} · {int(g['size'].sum()):,} reviews",
                            'source': 'question'})
        return out

    def subset_forecast(self, focus):
        """Forecast review volume (demand proxy) for the brand / feature the question is about."""
        brands = focus['brands'][:1]
        features = focus['features'][:1]
        if not brands and not features:
            return None
        rv = self._subset(brands, features).dropna(subset=['date'])
        if len(rv) < 60:
            return None
        key = (self.kb.built_at, tuple(brands), tuple(features))
        if key not in self._fc_cache:
            last = rv['date'].max()
            if last.day < 25:
                rv = rv[rv['date'] < last.to_period('M').to_timestamp()]
            m = rv.groupby(rv['date'].dt.to_period('M').dt.to_timestamp()).size()
            full = pd.date_range(m.index.min(), m.index.max(), freq='MS')
            counts = m.reindex(full, fill_value=0).iloc[-36:]
            if (counts > 0).sum() < 12:
                self._fc_cache[key] = None
            else:
                name = 'Review volume for ' + self._scope(brands, features)
                self._fc_cache[key] = forecasting.forecast_series(counts, name)
        fc = self._fc_cache[key]
        if not fc or not fc.get('forecast'):
            return None
        chart = forecast_chart(fc)
        chart['subtitle'] = (f"Demand proxy from {len(rv):,} dated reviews · "
                             + ', '.join(f"{m} backtest MAE {v['backtest_mae']:.1f}" for m, v in fc['models'].items()
                                         if v.get('backtest_mae') is not None))
        chart['source'] = 'question'
        return chart

    def rating_distribution(self, focus):
        rv = self._subset(focus['brands'] or None, focus['features'] or None)
        if rv.empty or rv['rating'].notna().sum() < MIN_GROUP * 2:
            return None
        dist = rv['rating'].dropna().round().astype(int).value_counts().sort_index()
        scope = self._scope(focus['brands'], focus['features']) or 'all reviews'
        return {'type': 'bar', 'title': f'Rating distribution ({_short(scope, 60)})',
                'labels': [f'{k}★' for k in dist.index], 'counts': [int(v) for v in dist],
                'datasets': [{'label': 'Reviews', 'data': [int(v) for v in dist]}],
                'subtitle': f"{int(dist.sum()):,} rated reviews", 'source': 'question'}

    # -- planning ---------------------------------------------------------------
    def plan(self, question, keys, analyses, rag, settings):
        """Return (charts, plan_info). Charts are ordered by relevance to the question."""
        intents = detect_intents(question)
        if keys == ['forecast']:   # the Forecasting Agent was picked explicitly
            intents.add('forecast')
        focus = self.focus(question, rag, settings)
        charts = []

        def add(c):
            if c and c.get('title') not in {x['title'] for x in charts}:
                charts.append(c)

        asked = {'brands': focus['brands'] if focus['brand_basis'] else [],
                 'features': focus['features'] if focus['feature_basis'] in (
                     'named in your question', 'linked to your question by the knowledge graph') else []}
        comp = analyses.get('competitor') or {}
        compare_brands = list(focus['brands'])
        if 'compare' in intents or len(compare_brands) >= 2:
            fb = focus['focus_brand']
            if fb and fb not in compare_brands:
                compare_brands.insert(0, fb)
            if len(compare_brands) < 2 and asked['features'] and not self.kb.reviews.empty:
                # "Which brands lead on <feature>?": the brands with the most reviews of that feature
                sub = self._subset(features=asked['features'])
                top = sub['brand'].dropna().value_counts()
                compare_brands += [b for b in top[top >= MIN_GROUP].index if b not in compare_brands][:6 - len(compare_brands)]
            if len(compare_brands) < 2 and comp.get('available'):
                rivals = [b['brand'] for b in comp.get('brands', []) if b['brand'] not in compare_brands]
                compare_brands += [b for b in rivals if b in focus['review_brands'] or not focus['review_brands']][:5 - len(compare_brands)]

        if 'forecast' in intents or 'churn' in intents:
            add(self.subset_forecast({**focus, **asked}))
            for c in pick_forecast_charts(question, analyses.get('forecast') or {}):
                add(c)
        if 'time' in intents and 'forecast' not in intents:
            for c in self.time_series(focus):
                add(c)
        if len(compare_brands) >= 2 and ('compare' in intents or len(focus['brands']) >= 2):
            if focus['features']:
                add(self.brand_feature_matrix(compare_brands, focus['features']))
            if 'price' in intents:
                add(self.price_vs_rating(compare_brands))
            add(self.brand_metric(compare_brands, 'rating' if 'rating' in intents or 'sentiment' not in intents else 'sentiment'))
        if 'time' in intents and 'forecast' in intents:
            for c in self.time_series(focus):
                add(c)
        if 'sentiment' in intents or asked['features'] or (focus['brands'] and not charts):
            add(self.feature_sentiment(focus))
        if 'rating' in intents or ('sentiment' in intents and (asked['features'] or asked['brands'])):
            add(self.rating_distribution({**focus, **asked}))
        if 'recommend' in intents or 'recommendation' in keys:
            add(filtered_recommendations(analyses.get('recommendation') or {}, focus))

        # Fill with the routed agents' overview charts (marked as such) so an answer always has a chart
        if len(charts) < 2:
            for k in keys:
                for c in (analyses.get(k) or {}).get('charts', [])[:1]:
                    if len(charts) >= 2 or any(x['title'][:25] == c['title'][:25] for x in charts):
                        break
                    add({**c, 'source': 'agent', 'subtitle': c.get('subtitle') or 'Overall view (not filtered to the question)'})
        info = {'intents': sorted(intents), 'brands': focus['brands'], 'brand_basis': focus['brand_basis'],
                'features': focus['features'], 'feature_basis': focus['feature_basis'],
                'compared_brands': compare_brands if len(compare_brands) >= 2 else []}
        return charts[:MAX_CHARTS], info


# -- helpers shared with the agents --------------------------------------------------------------
def forecast_chart(fc, history=24):
    hist = fc['history'][-history:]
    labels = [h['date'] for h in hist] + [p['date'] for p in fc['forecast']]
    pad = [None] * (len(hist) - 1)
    return {'type': 'line', 'title': f"{fc['name']}: history and {len(fc['forecast'])}-month forecast",
            'series': fc['name'], 'labels': labels, 'datasets': [
                {'label': 'Actual', 'data': [h['value'] for h in hist] + [None] * len(fc['forecast'])},
                {'label': 'Forecast (ensemble)', 'dashed': True,
                 'data': pad + [hist[-1]['value']] + [p['value'] for p in fc['forecast']]},
                *([{'label': 'Prophet 80% band (upper)', 'band': True,
                    'data': [None] * len(hist) + [p['upper'] for p in fc['forecast']]},
                   {'label': 'Prophet 80% band (lower)', 'band': True,
                    'data': [None] * len(hist) + [p['lower'] for p in fc['forecast']]}]
                  if fc['forecast'][0].get('upper') is not None else [])]}


FORECAST_WORDS = {
    'Revenue': ['revenue', 'sales', 'income', 'money'],
    'Units sold': ['unit', 'volume sold', 'sales volume', 'quantity'],
    'Active customers': ['active customer', 'customer base', 'users'],
    'Churn rate': ['churn', 'retention', 'attrition'],
    'Review volume (demand proxy)': ['demand', 'review volume', 'number of reviews', 'how many reviews'],
    'Average sentiment': ['sentiment', 'satisfaction', 'happy', 'mood'],
}


def pick_forecast_charts(question, fc_analysis):
    charts = [c for c in fc_analysis.get('charts', []) if c.get('series')]
    if not charts:
        return []
    q = question.lower()
    wanted = [name for name, words in FORECAST_WORDS.items() if any(w in q for w in words)]
    chosen = [c for c in charts if c['series'] in wanted]
    if not chosen:
        chosen = charts[:1]
    return [{**c, 'source': 'question', 'subtitle': c.get('subtitle') or
             ('Series matched to your question' if wanted else 'Primary series (no specific metric named)')}
            for c in chosen[:2]]


def filtered_recommendations(rec_analysis, focus):
    recs = rec_analysis.get('recommendations') or []
    if not recs:
        return None
    terms = [t.lower() for t in focus['features'] + focus['brands']]
    matched = [r for r in recs if any(t in (r['title'] + ' ' + r['rationale']).lower() for t in terms)] if terms else []
    use = matched if matched else recs
    sub = ('Actions that mention ' + ', '.join(focus['features'] + focus['brands'])) if matched else 'All prioritised actions'
    return {'type': 'bar', 'horizontal': True, 'title': 'Recommendation priority score (0-100)',
            'labels': [r['title'][:48] for r in use], 'datasets': [{'label': 'Priority score', 'data': [r['score'] for r in use]}],
            'subtitle': sub, 'source': 'question' if matched else 'agent'}
