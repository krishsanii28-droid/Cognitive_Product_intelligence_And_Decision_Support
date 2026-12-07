"""Re-measure the Table 2 / Section 5.1-5.3 numbers on the paper-version code (no LLM calls).

Output: results/01_baseline.json
"""
import platform
import statistics
import time

from common import build_kb, save_json

import config
from agents import AgentCoordinator

# Same 10 questions perf_check.py used for routing; reused here for retrieval latency (paper: "over 10 queries").
QUESTIONS = [
    "What are customers' biggest complaints?",
    'Which features do customers like most?',
    'How do we compare with competitors on price and rating?',
    'Which brand has the highest market share?',
    'Which product features are trending up or down?',
    'What new topics are emerging in reviews?',
    'Forecast demand for the next three months',
    'Which customers are likely to churn?',
    'What should we prioritise next quarter?',
    'Recommend actions to improve product ratings',
]

out = {'machine': f'{platform.system()} {platform.release()} / {platform.version()}, Python {platform.python_version()}',
       'processor': platform.processor()}
kb, secs = build_kb()
out['kb_build_seconds'] = secs
s = kb.summary()
out['kb'] = {k: s[k] for k in ('reviews', 'products', 'features', 'vectors', 'graph', 'topic_source')}
out['feature_nodes'] = sorted(kb.graph.node(n)['label'] for n in kb.graph.nodes_of_type('Feature'))
out['topics'] = kb.topics.drop(columns=['feature_id']).sort_values('reviews', ascending=False).round(3).to_dict('records')

# Review -> product linkage
rv = kb.reviews
out['reviews_with_brand_pct'] = round(float(rv['brand'].notna().mean()) * 100, 2)

# Sentiment agreement (identical definition to perf_check.py)
r = rv.dropna(subset=['rating', 'sentiment'])
pos, neg = r[r['rating'] >= 4], r[r['rating'] <= 2]
clear = r[(r['rating'] >= 4) | (r['rating'] <= 2)]
agree = (clear['rating'] >= 4) == (clear['sentiment'] >= 0.05)
textless = clear['full_text'].fillna('').str.strip().str.len() <= 3
clear_t = clear[~textless]
agree_t = (clear_t['rating'] >= 4) == (clear_t['sentiment'] >= 0.05)
out['sentiment_validation'] = {
    'polar_reviews': int(len(clear)), 'agreement_pct': round(float(agree.mean()) * 100, 2),
    'polar_reviews_with_text': int(len(clear_t)), 'agreement_pct_with_text': round(float(agree_t.mean()) * 100, 2),
    'mean_sentiment_4_5_star': round(float(pos['sentiment'].mean()), 3),
    'mean_sentiment_1_2_star': round(float(neg['sentiment'].mean()), 3),
    'pearson_r_sentiment_rating': round(float(r['sentiment'].corr(r['rating'])), 3),
    'note': 'positive = 4-5 stars, negative = 1-2 stars, VADER sign threshold 0.05',
}

coord = AgentCoordinator(kb, type('NoLLM', (), {'available': False})(), lambda: {'focus_brand': None})
agents = {}
for key in ('voice', 'competitor', 'trend', 'forecast', 'recommendation'):
    t = time.perf_counter()
    res = coord.analysis(key)
    agents[key] = {'seconds': round(time.perf_counter() - t, 2), 'available': res.get('available', True)}
out['agent_seconds'] = agents

coord.rag.retrieve('warm up')
lat, paths, sims = [], [], []
per_q = []
for q in QUESTIONS:
    t = time.perf_counter()
    ctx = coord.rag.retrieve(q)
    dt = time.perf_counter() - t
    lat.append(dt)
    paths.append(len(ctx['paths']))
    sims += [sn['score'] for sn in ctx['snippets']]
    per_q.append({'q': q, 'ms': round(dt * 1000, 1), 'snippets': len(ctx['snippets']), 'paths': len(ctx['paths']),
                  'entities': len(ctx['entities'])})
out['retrieval'] = {'queries': len(QUESTIONS), 'mean_ms': round(statistics.mean(lat) * 1000, 1),
                    'max_ms': round(max(lat) * 1000, 1), 'median_ms': round(statistics.median(lat) * 1000, 1),
                    'mean_paths': round(statistics.mean(paths), 2), 'mean_evidence_cosine': round(statistics.mean(sims), 3),
                    'per_question': per_q}
out['config'] = {'GEMINI_MODEL': config.GEMINI_MODEL, 'EMBEDDING_MODEL': config.EMBEDDING_MODEL,
                 'EMBED_MAX_TOKENS': config.EMBED_MAX_TOKENS, 'MAX_ROWS': config.MAX_ROWS}
save_json('01_baseline.json', out)
