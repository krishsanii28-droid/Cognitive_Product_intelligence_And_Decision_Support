"""
End-to-end tests with synthetic datasets whose column names differ from the bundled samples,
to check that schema detection, the knowledge base, GraphRAG, forecasting and every agent work
on arbitrary input. Run with:  python -m unittest test_app -v
"""
import json
import os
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

    def test_routing(self):
        self.assertEqual(self.coord.route('forecast revenue next quarter')[0], 'forecast')
        self.assertIn('competitor', self.coord.route('how is our pricing versus competitors'))


if __name__ == '__main__':
    unittest.main()
