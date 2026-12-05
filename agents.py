"""
Multi-agent layer. Each agent computes a data-driven analysis from the knowledge base
(no hard-coded findings), retrieves GraphRAG evidence for the user's question, and the
answer is written by Gemini from that grounded context (or by a deterministic report
writer when no LLM is configured).
"""
import json
import math
import re
import threading

import numpy as np
import pandas as pd

import forecasting
from charts import ChartPlanner, feeling_spec, feelings, forecast_chart
from graph_store import norm
from graphrag import GraphRAGEngine


def _r(x, n=3):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return None
    return round(float(x), n)


def _fmt(x):
    """Human-friendly number: 82,698 / 4.4 / 0.0154."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return 'n/a'
    x = float(x)
    if abs(x) >= 100:
        return f'{x:,.0f}'
    if abs(x) >= 1:
        return f'{x:,.2f}'.rstrip('0').rstrip('.')
    return f'{x:.4f}'.rstrip('0').rstrip('.') or '0'


def _pct(x):
    return f'{x * 100:.0f}%' if x is not None else 'n/a'


def _quote(text, n=160):
    text = ' '.join(str(text).split())
    return text if len(text) <= n else text[:n - 3] + '...'


BASE_RULES = """You are part of a Cognitive Product Intelligence platform that supports product managers.
Ground every claim in the ANALYSIS and GRAPHRAG CONTEXT provided in the user turn. Quote numbers from them;
never invent data, competitors, customers or figures.
Citations (the interface turns them into clickable evidence, so use exactly these forms):
- Cite a retrieved evidence snippet right after the claim it supports, as [S1] or [S2][S5]. Only cite labels that
  appear in the GRAPHRAG CONTEXT; never make up a label. A snippet supports a claim about a feature or brand only
  if its graph path reaches that feature or brand.
- Cite a computed agent finding (a number or ranking from the ANALYSIS) with the agent's tag in square brackets,
  using one of: {agent_tags}.
- Every number you quote needs an agent tag or a snippet label.
If the data cannot answer the question, say exactly what is missing and what dataset would answer it.
Write in clear GitHub-flavoured Markdown: a direct answer first, then supporting detail (short headings,
bullets or a compact table), then a brief "Why we think this" line that names the graph paths (by their [S#])
that connect the evidence to the features and brands in your answer.
Be concise; do not repeat the raw JSON."""


class Agent:
    key = name = icon = description = persona = ''
    doc_kinds = None

    def analyze(self, kb, settings, others=None):
        raise NotImplementedError

    def report(self, facts):
        """Markdown summary used when no LLM is configured."""
        raise NotImplementedError


# ---------------------------------------------------------------------------
class CustomerVoiceAgent(Agent):
    key, name, icon = 'voice', 'Customer Voice Agent', 'fa-volume-high'
    description = 'Sentiment, product-feature pain points and strengths from customer feedback'
    persona = ('You are the Customer Voice Agent. You analyse customer feedback: overall sentiment, which product '
               'features customers praise or complain about, and representative quotes.')
    doc_kinds = ('review',)

    def analyze(self, kb, settings, others=None):
        rv = kb.reviews
        if rv.empty:
            return {'available': False, 'reason': 'No customer review / feedback dataset is loaded.'}
        focus = settings.get('focus_brand')
        scope = 'all reviews'
        if focus and rv['brand'].notna().any():
            sub = rv[rv['brand'] == focus]
            if len(sub) >= 20:
                rv, scope = sub, f'reviews of {focus}'
        n = len(rv)
        overall = float(rv['sentiment'].mean())
        topics = []
        for topic, g in rv.groupby('topic'):
            topics.append({'feature': topic, 'reviews': int(len(g)), 'share': _r(len(g) / n),
                           'avg_sentiment': _r(g['sentiment'].mean()), 'avg_rating': _r(g['rating'].mean(), 2),
                           'positive_share': _r((g['sentiment'] > 0.05).mean()),
                           'negative_share': _r((g['sentiment'] < -0.05).mean()),
                           'neg_quotes': [_quote(t) for t in g.nsmallest(2, 'sentiment')['full_text']],
                           'pos_quotes': [_quote(t) for t in g.nlargest(1, 'sentiment')['full_text']]})
        topics.sort(key=lambda t: -t['reviews'])
        min_n = max(3, int(0.01 * n))
        eligible = [t for t in topics if t['reviews'] >= min_n] or topics
        pains = [t for t in eligible if t['avg_sentiment'] < overall - 0.05 or t['negative_share'] >= 0.25]
        pains.sort(key=lambda t: -(t['negative_share'] * math.log1p(t['reviews'])))
        relative = False
        if not pains:
            pains, relative = sorted(eligible, key=lambda t: t['avg_sentiment'])[:2], True
        strengths = [t for t in eligible if t['avg_sentiment'] >= overall and t['negative_share'] < 0.2
                     and t not in pains]
        strengths.sort(key=lambda t: -(t['avg_sentiment'] * math.log1p(t['reviews'])))
        monthly = []
        if rv['date'].notna().any():
            m = rv.dropna(subset=['date']).groupby(rv['date'].dt.to_period('M'))['sentiment'].agg(['mean', 'size'])
            monthly = [{'month': str(p), 'avg_sentiment': _r(r['mean']), 'reviews': int(r['size'])}
                       for p, r in m.tail(12).iterrows()]
        rating_dist = {}
        if rv['rating'].notna().any():
            rating_dist = {str(int(k)): int(v) for k, v in rv['rating'].round().value_counts().sort_index().items()}
        top = sorted(topics, key=lambda t: -t['reviews'])[:12]
        return {
            'available': True, 'scope': scope, 'reviews': n, 'avg_sentiment': _r(overall),
            'positive_share': _r((rv['sentiment'] > 0.05).mean()), 'negative_share': _r((rv['sentiment'] < -0.05).mean()),
            'avg_rating': _r(rv['rating'].mean(), 2), 'rating_scale': kb.rating_scale, 'rating_distribution': rating_dist,
            'feature_source': kb.topic_source, 'features': [{k: v for k, v in t.items() if 'quotes' not in k} for t in top],
            'pain_points': pains[:5], 'pain_points_are_relative': relative, 'strengths': strengths[:5],
            'sentiment_by_month': monthly,
            'charts': [{**feeling_spec('How customers feel about each topic', [t['feature'] for t in top],
                                       feelings(rv, 'topic').loc[[t['feature'] for t in top]],
                                       f"{scope} · {n:,} reviews · click a bar to read typical reviews",
                                       topic_axis=True), 'source': 'agent'}],
        }

    def report(self, f):
        if not f.get('available'):
            return f"**Customer Voice:** {f['reason']}"
        lines = [f"**Customer Voice** ({f['reviews']:,} {f['scope']}): **{_pct(f['positive_share'])} positive**, "
                 f"{_pct(f['negative_share'])} negative"
                 + (f", average rating **{f['avg_rating']}/{f['rating_scale']}**." if f['avg_rating'] else '.')]
        label = 'Relative weak spots' if f['pain_points_are_relative'] else 'Pain points'
        lines.append(f'\n**{label}:**')
        for p in f['pain_points']:
            lines.append(f"- **{p['feature']}**: {p['reviews']} reviews, {_pct(p['negative_share'])} negative, "
                         f"{_pct(p['positive_share'])} positive. _\"{p['neg_quotes'][0]}\"_")
        if f['strengths']:
            lines.append('\n**Strengths:**')
            for s in f['strengths'][:3]:
                lines.append(f"- **{s['feature']}**: {_pct(s['positive_share'])} positive across {s['reviews']} reviews.")
        return '\n'.join(lines)


# ---------------------------------------------------------------------------
class CompetitorIntelligenceAgent(Agent):
    key, name, icon = 'competitor', 'Competitor Intelligence Agent', 'fa-chess'
    description = 'Brand benchmarking: market share, pricing, ratings and feature-level gaps'
    persona = ('You are the Competitor Intelligence Agent. You benchmark brands/competitors on market share, price, '
               'rating and customer sentiment, and find feature-level gaps and advantages.')
    doc_kinds = ('product', 'review')

    def analyze(self, kb, settings, others=None):
        pr, rv = kb.products, kb.reviews
        has_rv_brand = not rv.empty and rv['brand'].notna().any()
        if (pr.empty or pr['brand'].isna().all()) and not has_rv_brand:
            return {'available': False, 'reason': 'No brand/competitor information found (need a product catalogue '
                                                  'with a brand/company column, or reviews with a brand column).'}
        table = pd.DataFrame()
        if not pr.empty and pr['brand'].notna().any():
            g = pr.dropna(subset=['brand']).groupby('brand')
            table = pd.DataFrame({'products': g.size(), 'avg_price': g['price'].mean(), 'avg_rating': g['rating'].mean(),
                                  'rating_count': g['rating_count'].sum(min_count=1),
                                  'market_share_given': g['market_share'].sum(min_count=1)})
        if has_rv_brand:
            g = rv.dropna(subset=['brand']).groupby('brand')
            rv_table = pd.DataFrame({'reviews': g.size(), 'avg_sentiment': g['sentiment'].mean(),
                                     'review_rating': g['rating'].mean()})
            table = table.join(rv_table, how='outer') if not table.empty else rv_table
        for col in ('products', 'avg_price', 'avg_rating', 'rating_count', 'market_share_given', 'reviews',
                    'avg_sentiment', 'review_rating'):
            if col not in table:
                table[col] = np.nan
        table['avg_rating'] = table['avg_rating'].fillna(table['review_rating'])
        if table['market_share_given'].notna().any():
            table['market_share'] = table['market_share_given']
            share_basis = 'market share column in the dataset'
        elif table['rating_count'].notna().any():
            table['market_share'] = table['rating_count'] / table['rating_count'].sum() * 100
            share_basis = 'share of total ratings (proxy for sales)'
        elif table['reviews'].notna().any():
            table['market_share'] = table['reviews'] / table['reviews'].sum() * 100
            share_basis = 'share of reviews (proxy)'
        else:
            table['market_share'] = table['products'] / table['products'].sum() * 100
            share_basis = 'share of listed products (proxy)'
        table = table.sort_values('market_share', ascending=False)

        def row(b, r):
            return {'brand': b, 'market_share_pct': _r(r['market_share'], 2), 'products': _r(r['products'], 0),
                    'avg_price': _r(r['avg_price'], 2), 'avg_rating': _r(r['avg_rating'], 2),
                    'reviews': _r(r['reviews'], 0), 'avg_sentiment': _r(r['avg_sentiment'])}
        brands = [row(b, r) for b, r in table.head(12).iterrows()]

        focus = settings.get('focus_brand')
        if not focus:
            focus = next((b for b in table.index if re.match(r'^(self\b|our\b)', str(b).lower())), None)
        comparison, gaps, advantages, leaders = None, [], [], []
        if focus in table.index:
            me = table.loc[focus]
            others_t = table.drop(index=focus)
            comparison = {
                'brand': focus, 'market_share_pct': _r(me['market_share'], 2),
                'share_rank': int(list(table.index).index(focus)) + 1, 'brands_compared': int(len(table)),
                'avg_price': _r(me['avg_price'], 2), 'market_avg_price': _r(others_t['avg_price'].mean(), 2),
                'price_index': _r(me['avg_price'] / others_t['avg_price'].mean(), 2)
                if others_t['avg_price'].notna().any() and not pd.isna(me['avg_price']) else None,
                'avg_rating': _r(me['avg_rating'], 2), 'market_avg_rating': _r(others_t['avg_rating'].mean(), 2),
                'avg_sentiment': _r(me['avg_sentiment']), 'market_avg_sentiment': _r(others_t['avg_sentiment'].mean()),
                'cheaper_than': [b for b, r in others_t.iterrows() if not pd.isna(r['avg_price']) and
                                 not pd.isna(me['avg_price']) and r['avg_price'] > me['avg_price']][:5],
                'higher_rated_competitors': [b for b, r in others_t.iterrows() if not pd.isna(r['avg_rating']) and
                                             not pd.isna(me['avg_rating']) and r['avg_rating'] > me['avg_rating']][:5],
            }
        if has_rv_brand:
            # Per brand and feature: average sentiment, and the share of the brand's reviews that are negative
            # mentions of that feature. The second measure still works when topic clusters split by polarity.
            brv = rv.dropna(subset=['brand'])
            brand_n = brv.groupby('brand').size()
            # Compare against the leading competitors with enough reviews to be meaningful
            main_rivals = [b for b in table.index if b != focus and brand_n.get(b, 0) >= 20][:10]
            bt = brv.groupby(['topic', 'brand'])['sentiment'].agg(['mean', 'size'])
            neg = brv[brv['sentiment'] < -0.05].groupby(['topic', 'brand']).size()
            bt['neg_rate'] = (neg.reindex(bt.index, fill_value=0) / bt.index.get_level_values('brand').map(brand_n)).values
            for topic, grp in bt.groupby(level=0):
                grp = grp.droplevel(0)
                solid = grp[grp['size'] >= 3]
                if len(solid) >= 2:
                    best = solid['mean'].idxmax()
                    leaders.append({'feature': topic, 'leader': best, 'sentiment': _r(solid.loc[best, 'mean']),
                                    'brands_compared': int(len(solid))})
                if focus not in grp.index or brand_n.get(focus, 0) < 10:
                    continue
                mine = grp.loc[focus]
                for b, r in grp.drop(index=focus).iterrows():
                    if b not in main_rivals:
                        continue
                    sent_gap = r['mean'] - mine['mean'] if min(r['size'], mine['size']) >= 5 else 0
                    neg_gap = mine['neg_rate'] - r['neg_rate']
                    if sent_gap >= 0.1 or (neg_gap >= 0.03 and mine['neg_rate'] >= 1.5 * r['neg_rate']):
                        gaps.append({'feature': topic, 'competitor': b, 'their_sentiment': _r(r['mean']),
                                     'our_sentiment': _r(mine['mean']), 'our_negative_mention_rate': _r(mine['neg_rate']),
                                     'their_negative_mention_rate': _r(r['neg_rate']),
                                     'gap': _r(max(sent_gap, neg_gap * 3))})
                    elif -sent_gap >= 0.1 or (-neg_gap >= 0.03 and r['neg_rate'] >= 1.5 * mine['neg_rate']):
                        advantages.append({'feature': topic, 'competitor': b, 'gap': _r(max(-sent_gap, -neg_gap * 3))})
            gaps.sort(key=lambda g: -g['gap'])
            advantages.sort(key=lambda g: -g['gap'])
            leaders.sort(key=lambda l: -l['brands_compared'])
        catalogue_features = []
        if not pr.empty and pr['category'].notna().any():
            catalogue_features = [{'brand': b, 'feature': c} for b, c in
                                  pr.dropna(subset=['brand', 'category'])[['brand', 'category']].head(15).values]

        charts = []
        priced = [b for b in brands if b['avg_price'] is not None and b['avg_rating'] is not None]
        if len(priced) >= 2:
            charts.append({'type': 'bubble', 'title': 'Competitive positioning: price vs rating (bubble = share)',
                           'datasets': [{'label': b['brand'], 'data': [{'x': b['avg_price'], 'y': b['avg_rating'],
                                                                        'r': 4 + min(26, (b['market_share_pct'] or 0) ** 0.5 * 3)}]}
                                        for b in priced[:10]],
                           'x_label': 'Average price', 'y_label': 'Average rating'})
        charts.append({'type': 'bar', 'title': f'Market share ({share_basis})', 'horizontal': True,
                       'labels': [b['brand'] for b in brands[:10]],
                       'datasets': [{'label': 'Share %', 'data': [b['market_share_pct'] for b in brands[:10]]}]})
        return {'available': True, 'brands_total': int(len(table)), 'share_basis': share_basis, 'brands': brands,
                'focus_comparison': comparison, 'feature_gaps': gaps[:8], 'feature_advantages': advantages[:5],
                'feature_leaders': leaders[:8], 'catalogue_features': catalogue_features, 'charts': charts}

    def report(self, f):
        if not f.get('available'):
            return f"**Competitor Intelligence:** {f['reason']}"
        lines = [f"**Competitor Intelligence** ({f['brands_total']} brands; share = {f['share_basis']}):"]
        for b in f['brands'][:5]:
            bits = [f"{b['market_share_pct']}% share"]
            if b['avg_price'] is not None:
                bits.append(f"avg price {_fmt(b['avg_price'])}")
            if b['avg_rating'] is not None:
                bits.append(f"rating {b['avg_rating']}")
            lines.append(f"- **{b['brand']}**: " + ', '.join(bits))
        c = f['focus_comparison']
        if c:
            lines.append(f"\n**{c['brand']}** ranks #{c['share_rank']} of {c['brands_compared']} by share"
                         + (f"; price index {c['price_index']} vs market" if c['price_index'] else '')
                         + (f"; rating {c['avg_rating']} vs market {c['market_avg_rating']}" if c['avg_rating'] else '') + '.')
        for g in f['feature_gaps'][:3]:
            lines.append(f"- Gap on **{g['feature']}** vs **{g['competitor']}**: {_pct(g['our_negative_mention_rate'])} of our "
                         f"reviews are negative mentions vs {_pct(g['their_negative_mention_rate'])} of theirs "
                         f"(sentiment {g['our_sentiment']} vs {g['their_sentiment']}).")
        if not c and f['feature_leaders']:
            lines.append('\n**Feature leaders:** ' + '; '.join(f"{l['feature']} → {l['leader']}" for l in f['feature_leaders'][:4]))
        return '\n'.join(lines)


# ---------------------------------------------------------------------------
class MarketTrendAgent(Agent):
    key, name, icon = 'trend', 'Market Trend Agent', 'fa-arrow-trend-up'
    description = 'Emerging market trends, rising/falling feature topics and new vocabulary'
    persona = ('You are the Market Trend Agent. You identify emerging market trends, which product features are gaining '
               'or losing attention, and new terms customers are starting to use.')
    doc_kinds = ('review', 'product', 'record')

    def analyze(self, kb, settings, others=None):
        out = {'available': False, 'external_trends': [], 'rising_features': [], 'falling_features': [],
               'emerging_terms': [], 'charts': []}
        if not kb.trends.empty:
            tr = kb.trends.copy()
            tr['score'] = tr['impact'].fillna(0) * 10 + np.log1p(tr['volume'].fillna(0))
            for t in tr.sort_values('score', ascending=False).head(10).itertuples():
                nid = 'trend:' + norm(t.name)
                linked = [kb.graph.node(n)['label'] for n, rel, _ in kb.graph.neighbors(nid, rel='AFFECTS')]
                out['external_trends'].append({'trend': t.name, 'impact': _r(t.impact, 1), 'volume': _r(t.volume, 0),
                                               'date': None if pd.isna(t.date) else str(t.date.date()),
                                               'keywords': t.keywords, 'linked_features': linked})
            out['available'] = True
        rv = kb.reviews.dropna(subset=['date']) if not kb.reviews.empty else pd.DataFrame()
        if len(rv) >= 30:
            start, end = rv['date'].min(), rv['date'].max()
            span = (end - start).days
            if span >= 60:
                cutoff = end - pd.Timedelta(days=max(30, int(span * 0.25)))
                recent, past = rv[rv['date'] > cutoff], rv[rv['date'] <= cutoff]
                out['window'] = {'recent_from': str(cutoff.date()), 'recent_to': str(end.date()),
                                 'recent_reviews': int(len(recent)), 'earlier_reviews': int(len(past))}
                if len(recent) >= 10 and len(past) >= 10:
                    rs, ps = recent['topic'].value_counts(normalize=True), past['topic'].value_counts(normalize=True)
                    mom = []
                    for topic in set(rs.index) | set(ps.index):
                        r_share, p_share = rs.get(topic, 0.0), ps.get(topic, 0.0)
                        if recent['topic'].eq(topic).sum() + past['topic'].eq(topic).sum() < 5:
                            continue
                        mom.append({'feature': topic, 'recent_share': _r(r_share), 'earlier_share': _r(p_share),
                                    'change_pts': _r((r_share - p_share) * 100, 2),
                                    'recent_sentiment': _r(recent.loc[recent['topic'] == topic, 'sentiment'].mean()),
                                    'earlier_sentiment': _r(past.loc[past['topic'] == topic, 'sentiment'].mean())})
                    mom.sort(key=lambda m: -m['change_pts'])
                    out['rising_features'] = [m for m in mom if m['change_pts'] >= 1][:5]
                    out['falling_features'] = [m for m in mom[::-1] if m['change_pts'] <= -1][:5]
                    out['emerging_terms'] = self._emerging_terms(recent['full_text'], past['full_text'])
                    out['available'] = True
                    allm = out['rising_features'] + out['falling_features'][::-1]
                    if allm:
                        out['charts'].append({
                            'type': 'bar', 'horizontal': True, 'grouped': True, 'percent': True, 'topic_axis': True,
                            'title': 'Which topics customers talk about more or less: % of reviews, earlier vs recent',
                            'labels': [m['feature'] for m in allm],
                            'datasets': [{'label': f"Earlier (to {out['window']['recent_from']})", 'color': '#64748b',
                                          'data': [round(m['earlier_share'] * 100, 1) for m in allm]},
                                         {'label': f"Recent ({out['window']['recent_from']} to {out['window']['recent_to']})",
                                          'color': '#38bdf8', 'data': [round(m['recent_share'] * 100, 1) for m in allm]}],
                            'subtitle': f"{len(recent):,} recent vs {len(past):,} earlier reviews · topics whose share "
                                        f"changed by at least 1 point"})
        if out['external_trends'] and not out['charts']:
            ts = out['external_trends'][:8]
            out['charts'].append({'type': 'bar', 'title': 'Market trends by impact', 'horizontal': True,
                                  'labels': [t['trend'] for t in ts],
                                  'datasets': [{'label': 'Impact', 'data': [t['impact'] for t in ts]}]})
        if not out['available']:
            out['reason'] = ('No trends dataset is loaded and reviews lack enough dated history (need 30+ dated reviews '
                             'spanning 60+ days) to detect momentum.')
        return out

    @staticmethod
    def _emerging_terms(recent, past):
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer
        from knowledge import TOPIC_STOPWORDS
        cv = CountVectorizer(stop_words=list(ENGLISH_STOP_WORDS | TOPIC_STOPWORDS), ngram_range=(1, 2), min_df=3,
                             token_pattern=r'(?u)\b[a-zA-Z]{3,}\b', max_features=20000)
        try:
            cv.fit(pd.concat([recent, past]))
        except ValueError:
            return []
        rc = np.asarray(cv.transform(recent).sum(axis=0)).ravel()
        pc = np.asarray(cv.transform(past).sum(axis=0)).ravel()
        r_rate, p_rate = (rc + 1) / (rc.sum() + 1), (pc + 1) / (pc.sum() + 1)
        lift = r_rate / p_rate
        terms = cv.get_feature_names_out()
        # Single words must be 4+ letters (drops short function words of other languages); phrases always qualify
        idx = [i for i in np.argsort(-lift) if rc[i] >= 5 and lift[i] >= 1.5
               and (' ' in terms[i] or len(terms[i]) >= 4)][:10]
        return [{'term': terms[i], 'recent_mentions': int(rc[i]), 'lift': _r(lift[i], 2)} for i in idx]

    def report(self, f):
        if not f.get('available'):
            return f"**Market Trends:** {f['reason']}"
        lines = ['**Market Trends:**']
        for t in f['external_trends'][:4]:
            lines.append(f"- **{t['trend']}** (impact {_fmt(t['impact'])}, volume {_fmt(t['volume'])})"
                         + (f" → affects {', '.join(t['linked_features'])}" if t['linked_features'] else ''))
        for m in f['rising_features'][:3]:
            lines.append(f"- Rising: **{m['feature']}** +{m['change_pts']} pts of review share (sentiment {m['recent_sentiment']}).")
        for m in f['falling_features'][:2]:
            lines.append(f"- Falling: **{m['feature']}** {m['change_pts']} pts.")
        if f['emerging_terms']:
            lines.append('- Emerging terms: ' + ', '.join(f"`{t['term']}`" for t in f['emerging_terms'][:6]))
        return '\n'.join(lines)


# ---------------------------------------------------------------------------
class ForecastingAgent(Agent):
    key, name, icon = 'forecast', 'Forecasting Agent', 'fa-chart-line'
    description = 'Prophet + XGBoost demand/revenue forecasts and XGBoost customer churn prediction'
    persona = ('You are the Forecasting Agent. You forecast demand, revenue and other KPIs with Prophet and XGBoost '
               '(weighted by backtest accuracy) and predict customer churn with an XGBoost classifier. Always state '
               'the backtest error and the churn model quality (AUC) so users can judge reliability.')
    doc_kinds = ('review', 'record')

    def analyze(self, kb, settings, others=None):
        series = forecasting.monthly_series(kb)
        forecasts = [forecasting.forecast_series(s, name, non_negative=name != 'Average sentiment')
                     for name, s in list(series.items())[:4]]
        churn = None
        if kb.customer_sets:
            churn = forecasting.churn_from_labelled(*kb.customer_sets[0])
        elif not kb.reviews.empty:
            churn = forecasting.churn_from_activity(kb.reviews)
        if not forecasts and not (churn and churn.get('available')):
            return {'available': False, 'reason': 'No time series found: load a sales dataset (date + revenue/units) or '
                                                  'dated reviews; for churn, load customer data with a churn column.',
                    'churn': churn}
        # One chart per forecast series (tagged with `series`); the chart planner picks the ones the question asks about
        charts = [forecast_chart(fc) for fc in forecasts if fc['forecast']]
        slim = [{k: v for k, v in fc.items() if k != 'history'} | {'recent_history': fc['history'][-6:]} for fc in forecasts]
        return {'available': True, 'forecasts': slim, 'churn': churn, 'charts': charts}

    def report(self, f):
        if not f.get('available'):
            return f"**Forecasting:** {f['reason']}"
        lines = ['**Forecasting:**']
        for fc in f['forecasts']:
            if not fc['forecast']:
                lines.append(f"- {fc['name']}: {'; '.join(fc['notes'])}")
                continue
            models = ', '.join(f"{m} (backtest MAE {_fmt(v['backtest_mae'])})" if v['backtest_mae'] is not None else m
                               for m, v in fc['models'].items())
            lines.append(f"- **{fc['name']}**: {_fmt(fc['last_value'])} → **{_fmt(fc['forecast'][-1]['value'])}** by "
                         f"{fc['forecast'][-1]['date']} ({fc['change_pct']:+}%) using {models}.")
        c = f.get('churn')
        if c and c.get('available'):
            drivers = ', '.join(d['feature'] for d in c['top_drivers'][:3])
            lines.append(f"- **Churn**: {c['method']}. Churn rate {_pct(c['churn_rate'])}, AUC {c['auc']}, "
                         f"{c['high_risk_customers']} high-risk customers. Top drivers: {drivers}.")
        elif c:
            lines.append(f"- Churn model not trained: {c['reason']}")
        return '\n'.join(lines)


# ---------------------------------------------------------------------------
class RecommendationAgent(Agent):
    key, name, icon = 'recommendation', 'Recommendation Agent', 'fa-lightbulb'
    description = 'Synthesises all agents into prioritised, evidence-backed product actions'
    persona = ('You are the Recommendation Agent. You synthesise the findings of the Customer Voice, Competitor '
               'Intelligence, Market Trend and Forecasting agents into a prioritised list of concrete product and '
               'business actions. For each action give the expected impact, the evidence, and which agent found it.')
    doc_kinds = ('review', 'product')

    def analyze(self, kb, settings, others=None):
        voice, comp, trend, fc = (others or {}).get('voice', {}), (others or {}).get('competitor', {}), \
            (others or {}).get('trend', {}), (others or {}).get('forecast', {})
        recs = []

        def add(title, score, source, rationale, evidence=None, support=None):
            # Discount findings backed by few data points (support = number of reviews / observations)
            if support is not None:
                score *= 0.5 + 0.5 * min(1.0, support / 20)
            score = float(np.clip(score, 0, 100))
            priority = 'CRITICAL' if score >= 75 else 'HIGH' if score >= 55 else 'MEDIUM' if score >= 35 else 'LOW'
            recs.append({'title': title, 'score': round(score), 'priority': priority, 'source': source,
                         'rationale': rationale, 'evidence': evidence or []})

        if voice.get('available'):
            for p in voice['pain_points'][:3]:
                # Severity (40%+ negative = max) and reach (20%+ of all feedback = max), equally weighted
                score = 100 * (0.5 * min(1, p['negative_share'] / 0.4) + 0.5 * min(1, p['share'] * 5))
                add(f"Fix customer complaints about '{p['feature']}'", score, 'Customer Voice Agent',
                    f"{p['reviews']} reviews ({_pct(p['share'])} of feedback) with sentiment {p['avg_sentiment']} and "
                    f"{_pct(p['negative_share'])} negative.", p['neg_quotes'], support=p['reviews'])
        if comp.get('available'):
            for g in comp['feature_gaps'][:2]:
                add(f"Close the '{g['feature']}' gap with {g['competitor']}", 40 + 100 * g['gap'],
                    'Competitor Intelligence Agent',
                    f"{_pct(g['our_negative_mention_rate'])} of our reviews complain about {g['feature']} vs "
                    f"{_pct(g['their_negative_mention_rate'])} for {g['competitor']} (sentiment {g['our_sentiment']} vs "
                    f"{g['their_sentiment']}).")
            c = comp.get('focus_comparison')
            if c and c.get('price_index') and c.get('avg_rating') is not None and c.get('market_avg_rating') is not None:
                if c['price_index'] > 1.1 and c['avg_rating'] < c['market_avg_rating']:
                    add('Re-examine premium pricing', 60, 'Competitor Intelligence Agent',
                        f"We price at {c['price_index']}x the market average but rate {c['avg_rating']} vs {c['market_avg_rating']}.")
                elif c['price_index'] < 0.95 and c['avg_rating'] >= c['market_avg_rating']:
                    add('Capture pricing headroom (premium tier or price increase)', 45, 'Competitor Intelligence Agent',
                        f"We are {round((1 - c['price_index']) * 100)}% cheaper than the market average while rating "
                        f"{c['avg_rating']} vs {c['market_avg_rating']}; consider a premium tier.")
                elif c['price_index'] > 1.05 and c['avg_rating'] >= c['market_avg_rating']:
                    add('Defend premium positioning with value messaging', 35, 'Competitor Intelligence Agent',
                        f"Price index {c['price_index']} is justified by a higher rating ({c['avg_rating']} vs {c['market_avg_rating']}).")
        if trend.get('available'):
            for m in trend['rising_features'][:2]:
                if m['recent_sentiment'] is not None and m['recent_sentiment'] < 0:
                    add(f"Urgent: complaints about '{m['feature']}' are rising", 70 + m['change_pts'], 'Market Trend Agent',
                        f"Share of reviews up {m['change_pts']} pts with recent sentiment {m['recent_sentiment']}.")
                else:
                    add(f"Double down on '{m['feature']}' (growing interest)", 40 + 2 * m['change_pts'], 'Market Trend Agent',
                        f"Share of reviews up {m['change_pts']} pts; recent sentiment {m['recent_sentiment']}.")
            for t in trend['external_trends'][:2]:
                impact = t['impact'] or 5
                add(f"Respond to the '{t['trend']}' market trend", 30 + 5 * impact, 'Market Trend Agent',
                    f"Impact {_fmt(t['impact'])}, volume {_fmt(t['volume'])}"
                    + (f"; affects features: {', '.join(t['linked_features'])}." if t['linked_features']
                       else '; no existing product feature is linked to it yet (possible white space).'))
        if fc.get('available'):
            for f in fc['forecasts']:
                if f.get('change_pct') is None or f['name'] == 'Average sentiment':
                    continue
                # Trust a forecast in proportion to its backtest accuracy, and less when it is a proxy series
                mapes = [m['backtest_mape_pct'] for m in f['models'].values() if m.get('backtest_mape_pct') is not None]
                reliability = max(0.2, 1 - min(mapes) / 100) if mapes else 0.5
                if 'proxy' in f['name']:
                    reliability *= 0.7
                accuracy = f"; backtest error {min(mapes):.0f}%" if mapes else ''
                change = f['change_pct']
                detail = f"Forecast {change:+}% to {_fmt(f['forecast'][-1]['value'])} by {f['forecast'][-1]['date']}{accuracy}."
                if 'churn' in f['name'].lower():
                    if change > 5:
                        add('Act on rising churn rate', (50 + min(40, change)) * reliability, 'Forecasting Agent', detail)
                    continue
                if change < -5:
                    add(f"Counter the projected decline in {f['name'].lower()}", (40 + min(50, abs(change) / 2)) * reliability,
                        'Forecasting Agent', detail)
                elif change > 10:
                    add(f"Plan capacity and inventory for {f['name'].lower()} growth",
                        (30 + min(25, change / 2)) * reliability, 'Forecasting Agent', detail)
            ch = fc.get('churn')
            if ch and ch.get('available') and ch['top_drivers'] and (ch.get('auc') or 0) >= 0.65:
                add('Launch a retention programme for high-risk customers', 40 + 60 * min(1, ch['churn_rate'] * 2),
                    'Forecasting Agent', f"{ch['high_risk_customers']} customers scored ≥50% churn risk (model AUC "
                                         f"{ch['auc']}). Main drivers: {', '.join(d['feature'] for d in ch['top_drivers'][:3])}.")
        if voice.get('available') and voice['strengths']:
            s = voice['strengths'][0]
            add(f"Promote '{s['feature']}' in marketing", 30 + 20 * s['avg_sentiment'], 'Customer Voice Agent',
                f"Strongest feature: sentiment {s['avg_sentiment']} across {s['reviews']} reviews.", s['pos_quotes'],
                support=s['reviews'])
        recs.sort(key=lambda r: -r['score'])
        if not recs:
            return {'available': False, 'reason': 'The other agents did not find enough data to base recommendations on.'}
        top = recs[:8]
        return {'available': True, 'recommendations': top,
                'charts': [{'type': 'bar', 'horizontal': True, 'title': 'Recommendation priority score (0-100)',
                            'labels': [r['title'][:48] for r in top],
                            'datasets': [{'label': 'Priority score', 'data': [r['score'] for r in top]}]}]}

    def report(self, f):
        if not f.get('available'):
            return f"**Recommendations:** {f['reason']}"
        lines = ['**Prioritised recommendations:**', '', '| # | Action | Priority | Source | Why |', '|---|---|---|---|---|']
        for i, r in enumerate(f['recommendations'], 1):
            lines.append(f"| {i} | {r['title']} | {r['priority']} ({r['score']}) | {r['source']} | {r['rationale']} |")
        return '\n'.join(lines)


# ---------------------------------------------------------------------------
AGENT_CLASSES = [CustomerVoiceAgent, CompetitorIntelligenceAgent, MarketTrendAgent, ForecastingAgent, RecommendationAgent]

# Tags the model uses to cite an agent's computed findings, e.g. [Customer Voice]
AGENT_TAGS = {'voice': 'Customer Voice', 'competitor': 'Competitor Intelligence', 'trend': 'Market Trend',
              'forecast': 'Forecasting', 'recommendation': 'Recommendation'}

_BRACKET = re.compile(r'\[([^\[\]]{1,60})\](?!\()')
_SREF = re.compile(r'^S\d+$')


def check_citations(text, snippet_refs, agent_tags):
    """Compare the citations in an answer with what was retrieved / consulted.

    Returns the snippet labels and agent tags cited, the ones cited that were never retrieved or not
    consulted (`unknown_*`), and the retrieved snippets left uncited. Markdown links are ignored."""
    snippet_refs, agent_tags = list(snippet_refs), list(agent_tags)
    all_tags = {t.lower(): t for t in AGENT_TAGS.values()}
    cited_s, cited_a, unknown_s, unknown_a = [], [], [], []
    for m in _BRACKET.finditer(text or ''):
        for tok in re.split(r'[,;]\s*', m.group(1).strip()):
            tok = tok.strip()
            if _SREF.match(tok):
                (cited_s if tok in snippet_refs else unknown_s).append(tok)
                continue
            name = re.sub(r'\s+agent$', '', tok, flags=re.I).strip().lower()
            if name in all_tags:
                tag = all_tags[name]
                (cited_a if tag in agent_tags else unknown_a).append(tag)
    cited_s, cited_a = list(dict.fromkeys(cited_s)), list(dict.fromkeys(cited_a))
    return {'cited_snippets': cited_s, 'cited_agents': cited_a,
            'unknown_snippets': list(dict.fromkeys(unknown_s)), 'unknown_agents': list(dict.fromkeys(unknown_a)),
            'uncited_snippets': [r for r in snippet_refs if r not in cited_s],
            'ok': not unknown_s and not unknown_a}


ROUTING_KEYWORDS = {
    'voice': ['sentiment', 'review', 'complain', 'customer', 'feedback', 'pain', 'like', 'dislike', 'satisf', 'quality',
              'praise', 'issue', 'problem', 'feel', 'opinion', 'happy', 'unhappy', 'feature'],
    'competitor': ['competitor', 'compet', 'brand', 'price', 'pricing', 'market share', ' vs', 'versus', 'compare',
                   'rival', 'benchmark', 'cheaper', 'expensive', 'position'],
    'trend': ['trend', 'emerging', 'rising', 'growing', 'momentum', 'popular', 'new term', 'buzz', 'social', 'market'],
    'forecast': ['forecast', 'predict', 'projection', 'next month', 'next quarter', 'demand', 'revenue', 'sales',
                 'churn', 'future', 'growth', 'outlook', 'retention'],
    'recommendation': ['recommend', 'should', 'strategy', 'improve', 'action', 'priorit', 'what to do', 'plan',
                       'roadmap', 'decision', 'next step', 'advice', 'suggest'],
}


class AgentCoordinator:
    """Routes a question to agents, gathers analyses + GraphRAG evidence and produces the answer."""

    def __init__(self, kb, llm, settings_provider):
        self.kb = kb
        self.llm = llm
        self.settings_provider = settings_provider
        self.agents = {cls.key: cls() for cls in AGENT_CLASSES}
        self.rag = GraphRAGEngine(kb)
        self.planner = ChartPlanner(kb)
        self._cache = {}
        self._lock = threading.Lock()

    def agent_list(self):
        return [{'key': 'auto', 'name': 'Auto (all agents collaborate)', 'icon': 'fa-wand-magic-sparkles',
                 'description': 'Routes your question to the right specialist agents and merges their answers'}] + \
               [{'key': a.key, 'name': a.name, 'icon': a.icon, 'description': a.description} for a in self.agents.values()]

    # -- analyses (cached per knowledge-base build and settings) -------------
    def analysis(self, key):
        settings = self.settings_provider()
        cache_key = (key, self.kb.built_at, json.dumps(settings, sort_keys=True))
        with self._lock:
            if cache_key in self._cache:
                return self._cache[cache_key]
        others = None
        if key == 'recommendation':
            others = {k: self.analysis(k) for k in ('voice', 'competitor', 'trend', 'forecast')}
        try:
            result = self.agents[key].analyze(self.kb, settings, others)
        except Exception as e:
            result = {'available': False, 'reason': f'Analysis failed: {type(e).__name__}: {e}'}
        with self._lock:
            self._cache[cache_key] = result
        return result

    def route(self, question):
        q = question.lower()
        scores = {k: sum(1 for w in words if w in q) for k, words in ROUTING_KEYWORDS.items()}
        chosen = [k for k, s in sorted(scores.items(), key=lambda kv: -kv[1]) if s > 0]
        if not chosen:
            return ['voice', 'competitor', 'trend', 'forecast', 'recommendation']
        # Auto mode is a team answer: the Recommendation agent always turns the findings into actions
        if 'recommendation' not in chosen:
            chosen.append('recommendation')
        return chosen

    # -- answering ------------------------------------------------------------
    def respond(self, question, agent_key, history):
        """Generator of (event, payload) tuples: 'meta' once, 'token' many, then 'done'."""
        keys = self.route(question) if agent_key == 'auto' else [agent_key]
        doc_kinds = None
        if len(keys) == 1:
            doc_kinds = self.agents[keys[0]].doc_kinds
        rag = self.rag.retrieve(question, doc_kinds=doc_kinds)
        analyses = {k: self.analysis(k) for k in keys}
        settings = self.settings_provider()
        try:
            charts, chart_plan = self.planner.plan(question, keys, analyses, rag, settings)
        except Exception as e:  # never lose the answer because of a chart
            charts, chart_plan = [], {'error': f'{type(e).__name__}: {e}'}
            for k in keys:
                charts.extend(analyses[k].get('charts', [])[:1])
        tags = [AGENT_TAGS[k] for k in keys]
        meta = {'agents': [self.agents[k].name for k in keys], 'agent_keys': keys, 'agent_tags': tags,
                'agent_findings': {AGENT_TAGS[k]: self.agents[k].report(analyses[k]) for k in keys},
                'charts': charts, 'chart_plan': chart_plan,
                'sources': rag['snippets'], 'paths': rag['paths'], 'seed_paths': rag.get('seed_paths', []),
                'seed_entities': rag.get('seed_entities', []),
                'entities': [e['label'] for e in rag['entities'][:10]], 'llm': self.llm.available}
        yield 'meta', meta
        refs = [s['ref'] for s in rag['snippets']]

        if self.llm.available:
            system = BASE_RULES.replace('{agent_tags}', ', '.join(f'[{t}]' for t in tags)) + '\n\n' + \
                '\n'.join(self.agents[k].persona for k in keys)
            if len(keys) > 1:
                system += ('\n\nYou are answering as a team. Structure the answer by agent where useful, '
                           'and end with the Recommendation Agent\'s prioritised actions.')
            facts = {self.agents[k].name: {kk: vv for kk, vv in analyses[k].items() if kk != 'charts'} for k in keys}
            facts_json = json.dumps(facts, default=str)
            if len(facts_json) > 24000:
                facts_json = facts_json[:24000] + ' ...(truncated)'
            user_msg = (f"QUESTION: {question}\n\n"
                        f"FOCUS BRAND (our product): {settings.get('focus_brand') or 'not set'}\n\n"
                        f"=== ANALYSIS (computed from the loaded datasets) ===\n{facts_json}\n\n"
                        f"=== GRAPHRAG CONTEXT ===\n{GraphRAGEngine.to_prompt(rag)}")
            answer = []
            try:
                for chunk in self.llm.stream(system, history[-8:], user_msg):
                    answer.append(chunk)
                    yield 'token', chunk
                yield 'citations', check_citations(''.join(answer), refs, tags)
                yield 'done', {}
                return
            except Exception as e:
                yield 'token', f'> Gemini request failed ({type(e).__name__}: {e}). Showing the analytical report instead.\n\n'
        text = []
        for event, chunk in self._fallback(question, keys, analyses, rag):
            text.append(chunk)
            yield event, chunk
        yield 'citations', check_citations(''.join(text), refs, tags)
        yield 'done', {}

    def _fallback(self, question, keys, analyses, rag):
        parts = []
        if not self.llm.available:
            parts.append('> _Gemini is not configured (set `GEMINI_API_KEY`), so this is the agents\' analytical '
                         'report rather than a conversational answer._\n')
        for k in keys:
            parts.append(self.agents[k].report(analyses[k]) + f'\n\n_Source: [{AGENT_TAGS[k]}]_')
        if rag['snippets']:
            parts.append('**Most relevant evidence for your question:**')
            lines = []
            for s in rag['snippets'][:4]:
                about = [f"{e['type'].lower()} *{_quote(e['label'], 50)}*" for e in s.get('evidence', {}).get('entities', [])
                         if e['type'] in ('Feature', 'Brand')]
                lines.append(f"- [{s['ref']}] {_quote(s['text'], 220)}" + (f" ({'; '.join(about)})" if about else ''))
            parts.append('\n'.join(lines))
        text = '\n\n'.join(parts)
        for i in range(0, len(text), 400):
            yield 'token', text[i:i + 400]
