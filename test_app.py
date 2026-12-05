"""
End-to-end tests with synthetic datasets whose column names differ from the bundled samples,
to check that schema detection, the knowledge base, GraphRAG, forecasting and every agent work
on arbitrary input. Run with:  python -m unittest test_app -v
"""
import json
import os
import re
import shutil
import tempfile
import unittest

import numpy as np
import pandas as pd

_TMP = tempfile.mkdtemp(prefix='cpi_test_')
os.environ['CPI_DATA_DIR'] = _TMP
os.environ['GEMINI_API_KEY'] = ''   # tests exercise the offline report path
os.environ.pop('GOOGLE_API_KEY', None)

import config  # noqa: E402
import ingest  # noqa: E402
from agents import AgentCoordinator  # noqa: E402
from knowledge import KnowledgeBase  # noqa: E402
from llm import GeminiLLM  # noqa: E402

RNG = np.random.default_rng(7)
BRANDS = ['Lumina', 'Verdant', 'Northwind', 'Acme Skin']
ASPECTS = {
    'scent': ['The fragrance is lovely and lasts all day', 'Smell is too strong and chemical, gave me a headache'],
    'packaging': ['Sturdy packaging and nice pump dispenser', 'Bottle arrived leaking, pump broke after a week'],
    'price': ['Way too expensive for such a small bottle', 'Great value for the money, cheap and effective'],
    'texture': ['Absorbs quickly, not greasy at all', 'Very greasy texture, left my skin oily and sticky'],
}


def _write(tmpdir, name, content):
    path = os.path.join(tmpdir, name)
    if isinstance(content, pd.DataFrame):
        content.to_csv(path, index=False)
    else:
        with open(path, 'w', encoding='utf-8') as f:
            if name.endswith('.jsonl'):
                f.write('\n'.join(json.dumps(r) for r in content))
            else:
                json.dump(content, f)
    return path


def make_datasets(tmpdir):
    products = [{'item_code': f'P{i:03d}', 'product_name': f'{b} {a.title()} Lotion', 'company': b,
                 'list_price': round(float(RNG.uniform(8, 40)), 2), 'avg_stars': round(float(RNG.uniform(3, 5)), 1),
                 'num_ratings': int(RNG.integers(10, 2000))}
                for i, (b, a) in enumerate((b, a) for b in BRANDS for a in ASPECTS)]
    reviews = []
    start = pd.Timestamp('2024-01-01')
    for i in range(600):
        p = products[int(RNG.integers(len(products)))]
        aspect = list(ASPECTS)[int(RNG.integers(4))]
        # Lumina is bad at packaging, and packaging complaints grow over time
        neg_prob = 0.75 if (p['company'] == 'Lumina' and aspect == 'packaging') else 0.3
        neg_prob += 0.2 * (i / 600) if aspect == 'packaging' else 0
        neg = RNG.random() < neg_prob
        reviews.append({'review_body': ASPECTS[aspect][1 if neg else 0] + f' (order {i})',
                        'stars_given': int(RNG.integers(1, 3) if neg else RNG.integers(4, 6)),
                        'reviewer': f'U{int(RNG.integers(0, 150))}', 'item_code': p['item_code'],
                        'posted_at': (start + pd.Timedelta(days=int(i * 1.2))).isoformat()})
    sales = pd.DataFrame({'period': pd.date_range('2023-01-01', periods=20, freq='MS').strftime('%Y-%m'),
                          'net_revenue': (10000 + np.arange(20) * 400 + RNG.normal(0, 300, 20)).round(2),
                          'units': (500 + np.arange(20) * 15).astype(int)})
    customers = pd.DataFrame({'customer_id': [f'C{i}' for i in range(300)],
                              'tenure_months': RNG.integers(1, 60, 300),
                              'monthly_charges': RNG.uniform(10, 90, 300).round(2),
                              'plan': RNG.choice(['basic', 'pro', 'team'], 300)})
    customers['churned'] = np.where((customers['tenure_months'] < 12) & (customers['monthly_charges'] > 50), 'Yes',
                                    np.where(RNG.random(300) < 0.03, 'Yes', 'No'))
    trends = [{'keyword': 'refillable packaging', 'search_volume': 5400, 'impact': 9},
              {'keyword': 'fragrance-free formulas', 'search_volume': 3100, 'impact': 7}]
    return [_write(tmpdir, 'catalogue.json', products), _write(tmpdir, 'feedback.jsonl', reviews),
            _write(tmpdir, 'monthly_sales.csv', sales), _write(tmpdir, 'subscribers.csv', customers),
            _write(tmpdir, 'market_trends.json', trends)]


class PlatformTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = tempfile.mkdtemp(prefix='cpi_src_')
        for path in make_datasets(cls.src):
            entry = ingest.register_file(path)
            ingest.ingest_entry(entry, preferred_keys=ingest.collect_key_values(exclude_id=entry['id']))
        cls.entries = {e['name']: e for e in ingest.load_registry()}
        cls.kb = KnowledgeBase().build(ingest.load_registry())
        cls.settings = {'focus_brand': 'Lumina'}
        cls.coord = AgentCoordinator(cls.kb, GeminiLLM(api_key=''), lambda: cls.settings)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.src, ignore_errors=True)
        shutil.rmtree(_TMP, ignore_errors=True)

    def test_kind_detection(self):
        kinds = {n: e['kind'] for n, e in self.entries.items()}
        self.assertEqual(kinds, {'catalogue.json': 'products', 'feedback.jsonl': 'reviews', 'monthly_sales.csv': 'sales',
                                 'subscribers.csv': 'customers', 'market_trends.json': 'trends'})

    def test_role_detection(self):
        r = self.entries['feedback.jsonl']['roles']
        self.assertEqual((r['text'], r['rating'], r['customer'], r['date']),
                         ('review_body', 'stars_given', 'reviewer', 'posted_at'))
        p = self.entries['catalogue.json']['roles']
        self.assertEqual((p['brand'], p['price'], p['rating'], p['rating_count']),
                         ('company', 'list_price', 'avg_stars', 'num_ratings'))
        self.assertEqual(self.entries['subscribers.csv']['roles']['churn'], 'churned')

    def test_reviews_linked_to_products(self):
        self.assertGreater(self.kb.reviews['brand'].notna().mean(), 0.95)

    def test_sentiment_and_topics(self):
        self.assertTrue(self.kb.reviews['sentiment'].between(-1, 1).all())
        self.assertGreaterEqual(len(self.kb.topics), 2)

    def test_graph_and_vectors(self):
        types = self.kb.graph.stats()['by_type']
        for t in ('Review', 'Customer', 'Product', 'Brand', 'Feature', 'Trend', 'Period'):
            self.assertIn(t, types)
        self.assertGreater(len(self.kb.store), 600)
        self.assertNotIn('fallback', self.kb.embedder.backend)

    def test_graphrag_retrieval(self):
        ctx = self.coord.rag.retrieve('leaking bottle and broken pump')
        self.assertTrue(ctx['snippets'])
        self.assertIn('pump', ctx['snippets'][0]['text'].lower())
        self.assertTrue(ctx['paths'])

    def test_customer_voice_finds_packaging_pain(self):
        f = self.coord.analysis('voice')
        self.assertTrue(f['available'])
        self.assertTrue(any('pump' in p['feature'].lower() or 'leak' in p['feature'].lower() or 'bottle' in p['feature'].lower()
                            or 'packag' in p['feature'].lower() for p in f['pain_points']), f['pain_points'])

    def test_competitor_gap(self):
        f = self.coord.analysis('competitor')
        self.assertTrue(f['available'])
        self.assertEqual(f['focus_comparison']['brand'], 'Lumina')
        self.assertTrue(f['feature_gaps'])

    def test_trends(self):
        f = self.coord.analysis('trend')
        self.assertTrue(f['available'])
        self.assertEqual(f['external_trends'][0]['trend'], 'refillable packaging')

    def test_forecasting_models(self):
        f = self.coord.analysis('forecast')
        self.assertTrue(f['available'])
        revenue = next(fc for fc in f['forecasts'] if fc['name'] == 'Revenue')
        self.assertIn('Prophet', revenue['models'])
        self.assertIn('XGBoost', revenue['models'])
        self.assertIsNotNone(revenue['models']['Prophet']['backtest_mae'])
        self.assertEqual(len(revenue['forecast']), config.FORECAST_HORIZON)
        self.assertTrue(f['churn']['available'])
        self.assertGreater(f['churn']['auc'], 0.7)

    def test_recommendations(self):
        f = self.coord.analysis('recommendation')
        self.assertTrue(f['available'])
        self.assertGreaterEqual(len(f['recommendations']), 3)
        self.assertEqual({r['source'] for r in f['recommendations']} & {'Customer Voice Agent', 'Forecasting Agent'},
                         {'Customer Voice Agent', 'Forecasting Agent'})

    def test_chat_response_each_agent(self):
        for key in ('auto', 'voice', 'competitor', 'trend', 'forecast', 'recommendation'):
            events = list(self.coord.respond('What should we do about packaging complaints?', key, []))
            self.assertEqual(events[0][0], 'meta')
            self.assertEqual(events[-1][0], 'done')
            text = ''.join(p for e, p in events if e == 'token')
            self.assertGreater(len(text), 50, key)

    # -- evidence tracing --------------------------------------------------------------
    def test_evidence_path_per_snippet_reaches_feature(self):
        ctx = self.coord.rag.retrieve('leaking bottle and broken pump')
        reviews = [s for s in ctx['snippets'] if s['kind'] == 'review']
        self.assertTrue(reviews)
        for s in reviews:
            ev = s['evidence']
            types = {n['type'] for n in ev['nodes'].values()}
            self.assertIn('Feature', types, s['ref'])
            self.assertIn('Product', types, s['ref'])
            # The feature on the path is the one the review is filed under
            feats = [n['label'] for n in ev['entities'] if n['type'] == 'Feature']
            self.assertIn(s['meta']['feature'], feats)
            self.assertIn({'src': s['node'], 'rel': 'MENTIONS', 'dst': 'feature:' + __import__('graph_store').norm(s['meta']['feature'])},
                          [{k: h[k] for k in ('src', 'rel', 'dst')} for h in ev['hops']])
            # Each path string is tagged with the snippet it explains
            self.assertTrue(any(p.startswith(f"[{s['ref']}] ") for p in ctx['paths']))

    def test_evidence_labels_not_truncated(self):
        kg = self.kb.graph
        long_id = kg.add_node('product:LONGTEST', 'Product', 'A' * 90)
        self.assertEqual(kg.node_info(long_id)['label'], 'A' * 90)
        self.assertTrue(kg.describe(long_id).endswith('...)'))
        self.assertEqual(kg.describe(long_id, max_label=None), 'Product(' + 'A' * 90 + ')')
        kg.g.remove_node(long_id)

    def test_seed_paths_name_supporting_snippets(self):
        ctx = self.coord.rag.retrieve('Lumina packaging problems')
        refs = {s['ref'] for s in ctx['snippets']}
        self.assertIn('Lumina', [e['label'] for e in ctx['seed_entities'] if e['how'] == 'named in question'])
        self.assertTrue(ctx['seed_paths'])
        for p in ctx['seed_paths']:
            self.assertTrue(set(p['supports']) <= refs)
            ids = {n['id'] for n in p['nodes']}
            for r in p['supports']:
                s = next(x for x in ctx['snippets'] if x['ref'] == r)
                self.assertTrue(ids & {e['id'] for e in s['evidence']['entities']})

    def test_check_citations(self):
        from agents import check_citations
        text = ('Packaging is the top complaint [S1][S3] and share fell [Market Trend]. See [S9] and '
                '[Forecasting Agent]; a [link](http://x) and [S2, S4] too.')
        c = check_citations(text, ['S1', 'S2', 'S3', 'S4'], ['Customer Voice', 'Market Trend'])
        self.assertEqual(c['cited_snippets'], ['S1', 'S3', 'S2', 'S4'])
        self.assertEqual(c['unknown_snippets'], ['S9'])
        self.assertEqual(c['cited_agents'], ['Market Trend'])
        self.assertEqual(c['unknown_agents'], ['Forecasting'])
        self.assertFalse(c['ok'])
        self.assertTrue(check_citations('No citations here.', ['S1'], [])['ok'])

    def test_fallback_answer_citations_traceable(self):
        events = list(self.coord.respond('Why do customers complain about leaking pumps?', 'voice', []))
        meta = events[0][1]
        self.assertEqual(meta['agent_tags'], ['Customer Voice'])
        self.assertIn('Customer Voice', meta['agent_findings'])
        check = next(p for e, p in events if e == 'citations')
        self.assertTrue(check['ok'], check)
        self.assertTrue(check['cited_snippets'])
        self.assertIn('Customer Voice', check['cited_agents'])
        for s in meta['sources']:
            self.assertIn('evidence', s)

    # -- question-specific charts ---------------------------------------------------------
    def _charts(self, question, agent='auto'):
        meta = next(p for e, p in self.coord.respond(question, agent, []) if e == 'meta')
        return meta['charts'], meta['chart_plan']

    def test_charts_follow_named_brands(self):
        charts, plan = self._charts('How does Lumina compare with Verdant on customer sentiment?')
        self.assertEqual(plan['brands'][:2], ['Lumina', 'Verdant'])
        brand_chart = next((c for c in charts if c.get('source') == 'question' and 'Lumina' in (c.get('labels') or [])),
                           None)
        self.assertIsNotNone(brand_chart, [(c['title'], c.get('labels')) for c in charts])
        self.assertEqual(set(brand_chart['labels']), {'Lumina', 'Verdant'})
        # Values are computed from the reviews, not invented
        rv = self.kb.reviews
        if 'rating' in brand_chart['title'].lower():
            for label, value in zip(brand_chart['labels'], brand_chart['datasets'][0]['data']):
                self.assertAlmostEqual(value, round(rv.loc[rv['brand'] == label, 'rating'].mean(), 2), places=2)
        else:
            # Stacked % positive / neutral / negative, each counted from the reviews
            self.assertTrue(brand_chart.get('stacked') and brand_chart.get('percent'))
            pos, neu, neg = (d['data'] for d in brand_chart['datasets'])
            for i, label in enumerate(brand_chart['labels']):
                s = rv.loc[rv['brand'] == label, 'sentiment']
                self.assertAlmostEqual(pos[i], round((s > 0.05).mean() * 100, 1), places=1)
                self.assertAlmostEqual(neg[i], round((s < -0.05).mean() * 100, 1), places=1)
                self.assertAlmostEqual(pos[i] + neu[i] + neg[i], 100, places=0)
                self.assertEqual(brand_chart['counts'][i], len(s))

    def test_topics_have_readable_names_and_details(self):
        info = self.kb.topic_info
        self.assertTrue(info)
        self.assertEqual(set(info), set(self.kb.reviews['topic'].dropna().unique()))
        names = list(info)
        self.assertEqual(len(names), len(set(names)))
        rv = self.kb.reviews
        for name, t in info.items():
            self.assertTrue(t['description'])
            self.assertTrue(t['name_source'] in ('keywords', 'closest topic in the built-in list', 'dataset column')
                            or t['name_source'].startswith('Gemini'), t['name_source'])
            g = rv[rv['topic'] == name]
            self.assertEqual(t['reviews'], len(g))
            self.assertAlmostEqual(t['positive_share'], (g['sentiment'] > 0.05).mean(), places=2)
            self.assertAlmostEqual(t['negative_share'], (g['sentiment'] < -0.05).mean(), places=2)
            texts = [' '.join(str(x).split()) for x in g['full_text']]
            for ex in t['examples']:   # typical reviews are real reviews of that group
                self.assertTrue(any(x.startswith(ex[:60]) for x in texts), ex)
            negs = [' '.join(str(x).split()) for x in g.loc[g['sentiment'] < -0.05, 'full_text']]
            for ex in t['complaints']:  # complaints are real negative reviews of that group
                self.assertTrue(any(x.startswith(ex[:60]) for x in negs), ex)

    def test_topic_names_without_llm_are_unique(self):
        from topic_names import group_stats
        rv = pd.DataFrame({'full_text': ['smells lovely, like fresh flowers all day', 'nice scent that lasts for hours',
                                         'too pricey for such a small bottle', 'cheap and good, would buy again',
                                         'great value for the money spent'],
                           'topic': ['smell / scent', 'smell / scent', 'price / value', 'price / value', 'price / value'],
                           'sentiment': [0.6, 0.4, -0.5, 0.3, 0.0], 'rating': [5, 4, 2, 4, 3],
                           'brand': ['A', 'A', 'B', 'B', 'A']})
        vecs = np.eye(5, 4, dtype='float32')
        stats = {g['key']: g for g in group_stats(rv, vecs, ['smell / scent', 'price / value'])}
        price = stats['price / value']
        self.assertEqual(price['terms'], ['price', 'value'])
        self.assertEqual(price['reviews'], 3)
        self.assertAlmostEqual(price['positive_share'], 1 / 3, places=3)
        self.assertAlmostEqual(price['negative_share'], 1 / 3, places=3)
        self.assertAlmostEqual(stats['smell / scent']['share'], 0.4, places=3)
        self.assertEqual(price['top_brands'][0], {'brand': 'B', 'reviews': 2})
        self.assertTrue(set(price['examples']) <= set(rv['full_text']))

    def test_charts_follow_named_feature_over_time(self):
        topic = self.kb.reviews['topic'].value_counts().index[0]
        term = max(re.findall(r'[a-z]{3,}', topic.lower()), key=len)
        charts, plan = self._charts(f'How has {term} sentiment changed over time?')
        self.assertIn(topic, plan['features'])
        lines = [c for c in charts if c['type'] == 'line' and c.get('source') == 'question']
        self.assertTrue(lines, [c['title'] for c in charts])
        self.assertIn(topic[:40], [d['label'] for d in lines[0]['datasets']])

    def test_forecast_chart_matches_metric(self):
        charts, _ = self._charts('Forecast revenue for next quarter', 'forecast')
        self.assertEqual(charts[0].get('series'), 'Revenue')
        charts, _ = self._charts('Forecast review volume demand for next quarter', 'forecast')
        self.assertIn('Review volume (demand proxy)', [c.get('series') for c in charts])

    def test_charts_differ_by_question(self):
        a, _ = self._charts('What are customers complaining about?', 'voice')
        b, _ = self._charts('How does Lumina compare with Northwind and Acme Skin?', 'competitor')
        self.assertNotEqual([c['title'] for c in a], [c['title'] for c in b])
        for c in a + b:
            self.assertIn(c.get('source'), ('question', 'agent'))

    def test_routing(self):
        self.assertEqual(self.coord.route('forecast revenue next quarter')[0], 'forecast')
        self.assertIn('competitor', self.coord.route('how is our pricing versus competitors'))
        # A single-topic question in Auto mode still gets a team answer
        self.assertEqual(self.coord.route("What are customers' biggest complaints?"), ['voice', 'recommendation'])


if __name__ == '__main__':
    unittest.main()
