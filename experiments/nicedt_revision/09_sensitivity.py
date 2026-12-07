"""Retrieval parameter sensitivity (R3.7 "parameter selection"). No LLM calls.

The paper's retrieval parameters are the implementation defaults; they were not tuned systematically.
This script varies them one at a time around those defaults on the 21 ablation questions and measures
how much the retrieved context changes:

  doc_tau    0.15  minimum cosine similarity for evidence documents (reviews / products)
  ent_tau    0.30  minimum cosine similarity for linked entities (features / brands / trends)
  n_ent      6     entity candidates from the entity vector search
  min_len    40    evidence texts shorter than this are used only as a last resort
  top_k      8     evidence snippets (2k candidates are fetched)
  hops       2     graph expansion depth
  fanout     10    neighbours expanded per node (highest edge weight first)
  max_nodes  200   graph expansion cap
  max_facts  15    entity facts put in the prompt

`retrieve()` below is GraphRAGEngine.retrieve (graphrag.py, paper version) with the constants turned into
arguments; the script first checks that with the default values it returns exactly what the app's engine
returns for every question. Routing and per-agent document kinds follow AgentCoordinator.respond.

Measures, per setting (mean over questions):
  snippets / entities / paths returned, questions with no evidence,
  snippet overlap with the default setting (share of the default snippets still retrieved),
  entity overlap (Jaccard) with the default setting,
  mean cosine similarity of the snippets to the question (an LLM-free relevance proxy),
  retrieval latency (ms, median of 3 runs).
Outputs: results/09_sensitivity.csv (per question), results/09_sensitivity.json (summary).

Run: .\\venv2\\Scripts\\python.exe experiments\\nicedt_revision\\09_sensitivity.py
"""
import csv
import json
import os
import statistics as st
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.environ.get('NICEDT_EXP_DIR', HERE)   # the experiments/nicedt_revision folder (for common.py)
sys.path.insert(0, EXP)
from common import build_kb  # noqa: E402  (also puts the project root on sys.path and chdirs there)

from agents import AgentCoordinator  # noqa: E402
from graphrag import ENTITY_KINDS, GraphRAGEngine  # noqa: E402
from llm import GeminiLLM  # noqa: E402

OUT_DIR = os.environ.get('NICEDT_OUT_DIR', os.path.join(EXP, 'results'))
os.makedirs(OUT_DIR, exist_ok=True)

QUESTIONS = [  # same 21 questions as 04_ablation_generate.py
    ('V1', 'What do customers dislike about these moisturisers?'),
    ('V2', 'Which product aspects get the most negative feedback?'),
    ('V3', 'How do buyers feel about the scent of these products?'),
    ('V5', 'Are people happy with the packaging?'),
    ('C1', 'How does our brand stack up against rival brands?'),
    ('C2', 'Which brands have the best average rating?'),
    ('C3', 'Are our products priced higher than similar products from other brands?'),
    ('C7', 'Which competitor is cheapest for similar products?'),
    ('T1', 'Which topics are becoming more common in recent reviews?'),
    ('T2', 'What is gaining popularity among beauty shoppers?'),
    ('T7', 'What is hot right now in the beauty market?'),
    ('T8', 'Which product categories are losing momentum?'),
    ('F1', 'How many reviews should we expect next month?'),
    ('F3', 'What will demand look like over the next three months?'),
    ('F5', 'Project sales for the next quarter.'),
    ('F8', 'What is the outlook for customer retention?'),
    ('R1', 'What should the product team focus on next?'),
    ('R2', 'Give me three actions to raise our ratings.'),
    ('R4', 'Which improvements would have the biggest impact?'),
    ('R7', 'What should we change in our packaging approach?'),
    ('EX', 'Which is the best beauty product sold and why?'),
]

DEFAULT = dict(doc_tau=0.15, ent_tau=0.3, n_ent=6, min_len=40, top_k=8, hops=2, fanout=10, max_nodes=200, max_facts=15)
GRID = {
    'doc_tau': [0.05, 0.10, 0.15, 0.20, 0.25, 0.30],
    'ent_tau': [0.20, 0.25, 0.30, 0.35, 0.40],
    'n_ent': [3, 6, 9, 12],
    'min_len': [0, 20, 40, 60, 80],
    'top_k': [4, 6, 8, 10, 12],
    'hops': [1, 2, 3],
    'fanout': [5, 10, 15, 20],
    'max_nodes': [50, 100, 200, 300, 500],
    'max_facts': [5, 10, 15, 20, 25],
}


def retrieve(eng, question, qv, doc_kinds, p):
    """GraphRAGEngine.retrieve with its constants as parameters (same order of operations)."""
    kb, kg = eng.kb, eng.kg
    evidence_kinds = doc_kinds or ('review', 'product', 'record')
    hits = kb.store.search(qv, top_k=p['top_k'] * 2, kinds=evidence_kinds, min_score=p['doc_tau'])
    substantive = [d for d in hits if len(d['text']) >= p['min_len']]
    snippets = (substantive + [d for d in hits if len(d['text']) < p['min_len']])[:p['top_k']]
    linked = kb.store.search(qv, top_k=p['n_ent'], kinds=ENTITY_KINDS, min_score=p['ent_tau'])
    seeds = list(dict.fromkeys(eng._name_mentions(question) + [d['node'] for d in linked]))
    doc_seeds = [d['node'] for d in snippets]
    reached = kg.expand(seeds + doc_seeds, max_hops=p['hops'], fanout=p['fanout'], max_nodes=p['max_nodes'])
    entities = []
    for n, (hops, _) in sorted(reached.items(), key=lambda kv: kv[1][0]):
        d = kg.node(n)
        if d['type'] in ('Feature', 'Brand', 'Trend', 'Product', 'Period') and len(entities) < p['max_facts']:
            entities.append(n)
    paths = []
    for doc in snippets[:5]:
        node = doc['node']
        chain = [node]
        for nb, rel, direction in kg.neighbors(node):
            if rel == 'WROTE' and direction == 'in':
                chain = [nb, node]
                break
        for rel_target in ('ABOUT', 'MENTIONS', 'OFFERED_BY'):
            nxt = [nb for nb, rel, direction in kg.neighbors(chain[-1]) if rel == rel_target and direction == 'out']
            if nxt:
                chain.append(nxt[0])
        last = chain[-1]
        if kg.node(last)['type'] == 'Feature':
            extra = [nb for nb, rel, _ in kg.neighbors(last) if rel in ('AFFECTS', 'SIMILAR_TO')]
            if extra:
                chain.append(extra[0])
        if len(chain) > 1:
            paths.append(kg.path_text(chain))
    for s in seeds[:4]:
        for nb, rel, _ in kg.neighbors(s, limit=40):
            if kg.node(nb)['type'] in ('Trend', 'Brand', 'Feature') and rel in ('AFFECTS', 'RELATES_TO', 'SIMILAR_TO'):
                paths.append(kg.path_text([s, nb]))
                break
    paths = list(dict.fromkeys(paths))[:8]
    return {'snippets': snippets, 'entities': entities, 'paths': paths, 'reached': len(reached), 'candidates': hits}


def main():
    kb, _ = build_kb()
    eng = GraphRAGEngine(kb)
    coord = AgentCoordinator(kb, GeminiLLM(), lambda: {'focus_brand': None})
    qs = []
    for qid, q in QUESTIONS:
        keys = coord.route(q)
        kinds = coord.agents[keys[0]].doc_kinds if len(keys) == 1 else None
        qs.append((qid, q, kinds, kb.embedder.encode([q])[0]))

    # 1. The re-parameterised retrieve must equal the app's engine at the defaults
    for qid, q, kinds, qv in qs:
        app = eng.retrieve(q, doc_kinds=kinds)
        mine = retrieve(eng, q, qv, kinds, DEFAULT)
        assert [s['text'] for s in app['snippets']] == [d['text'] for d in mine['snippets']], qid
        assert [e['id'] for e in app['entities']] == mine['entities'], qid
        assert app['paths'] == mine['paths'], qid
    print('check: re-parameterised retrieval == GraphRAGEngine.retrieve at the defaults for all', len(qs), 'questions')

    base = {qid: retrieve(eng, q, qv, kinds, DEFAULT) for qid, q, kinds, qv in qs}

    # How often each limit actually removes something at the default values
    all_kinds = ('review', 'product', 'record')
    binding = {
        'doc_tau': sum(1 for qid, q, kinds, qv in qs
                       if len(kb.store.search(qv, top_k=DEFAULT['top_k'] * 2, kinds=kinds or all_kinds, min_score=-1))
                       > len(base[qid]['candidates'])),
        'ent_tau': sum(1 for qid, q, kinds, qv in qs
                       if len(kb.store.search(qv, top_k=DEFAULT['n_ent'], kinds=ENTITY_KINDS, min_score=-1))
                       > len(kb.store.search(qv, top_k=DEFAULT['n_ent'], kinds=ENTITY_KINDS, min_score=DEFAULT['ent_tau']))),
        'min_len': sum(1 for b in base.values() if any(len(d['text']) < DEFAULT['min_len'] for d in b['candidates'])),
        'max_nodes': sum(1 for b in base.values() if b['reached'] >= DEFAULT['max_nodes']),
    }

    rows, summary = [], []
    for param, values in GRID.items():
        for v in values:
            p = dict(DEFAULT, **{param: v})
            per = []
            for qid, q, kinds, qv in qs:
                times = []
                for _ in range(3):
                    t = time.perf_counter()
                    r = retrieve(eng, q, qv, kinds, p)
                    times.append((time.perf_counter() - t) * 1000)
                b = base[qid]
                bs = {d['node'] for d in b['snippets']}
                rs = {d['node'] for d in r['snippets']}
                be, re_ = set(b['entities']), set(r['entities'])
                row = {
                    'param': param, 'value': v, 'default': v == DEFAULT[param], 'qid': qid,
                    'snippets': len(r['snippets']), 'entities': len(r['entities']), 'paths': len(r['paths']),
                    'nodes_reached': r['reached'], 'no_evidence': int(not r['snippets']),
                    'snippet_recall_vs_default': round(len(bs & rs) / len(bs), 3) if bs else None,
                    'entity_jaccard_vs_default': round(len(be & re_) / len(be | re_), 3) if (be | re_) else None,
                    'mean_snippet_similarity': round(st.mean(d['score'] for d in r['snippets']), 3) if r['snippets'] else None,
                    'short_snippets': sum(1 for d in r['snippets'] if len(d['text']) < 40),
                    'latency_ms': round(st.median(times), 1),
                }
                rows.append(row)
                per.append(row)

            def m(key):
                vals = [x[key] for x in per if x[key] is not None]
                return round(st.mean(vals), 3) if vals else None
            summary.append({'param': param, 'value': v, 'default': v == DEFAULT[param],
                            **{k: m(k) for k in ('snippets', 'entities', 'paths', 'nodes_reached',
                                                 'snippet_recall_vs_default', 'entity_jaccard_vs_default',
                                                 'mean_snippet_similarity', 'short_snippets', 'latency_ms')},
                            'no_evidence': sum(x['no_evidence'] for x in per)})
            s = summary[-1]
            print(f"{param:9s} {str(v):5s}{'*' if s['default'] else ' '} snip {s['snippets']:.1f} ent {s['entities']:.1f} "
                  f"paths {s['paths']:.1f} reached {s['nodes_reached']:.0f} none {s['no_evidence']:2d} "
                  f"snipRecall {s['snippet_recall_vs_default']} entJac {s['entity_jaccard_vs_default']} "
                  f"sim {s['mean_snippet_similarity']} short {s['short_snippets']} ms {s['latency_ms']}", flush=True)

    with open(os.path.join(OUT_DIR, '09_sensitivity.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(OUT_DIR, '09_sensitivity.json'), 'w', encoding='utf-8') as f:
        json.dump({
            'defaults': DEFAULT, 'questions': len(qs),
            'limits_binding_at_default': {k: f'{n}/{len(qs)} questions' for k, n in binding.items()},
            'summary': summary,
            'note': 'One parameter varied at a time, others at the defaults. No LLM calls. '
                    "snippet_recall_vs_default = share of the default setting's snippets still retrieved; "
                    'entity_jaccard_vs_default = overlap of the entity sets; mean_snippet_similarity = cosine '
                    'similarity of retrieved snippets to the question.'}, f, indent=2)
    print('limits binding at default:', binding)
    print('saved to', OUT_DIR)


if __name__ == '__main__':
    main()
