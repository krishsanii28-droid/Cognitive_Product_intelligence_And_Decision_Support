"""B4: reasoning-path validation.

For the evidence paths returned by the paper's (hybrid) retrieval on the 21 ablation questions, the chains are
rebuilt with node ids (same deterministic logic as GraphRAGEngine.retrieve, step 4) and checked:

  structural  : every hop is an edge of the graph in the stated direction
  data        : Review -ABOUT-> Product matches the review's own product id in the source data;
                Product -OFFERED_BY-> Brand matches the product's 'store' value;
                Review -MENTIONS-> Feature matches the cluster the review was assigned to
  semantic    : on a random sample of --sample paths (seed 42), an LLM judge (--judge, default gemini-3.5-flash,
                10 paths per request to stay within the free tier): is the evidence text consistent with the product
                title it is linked to, does it discuss the linked feature (if any), is it relevant to the question?
                The same sample goes to two authors (results/manual_check_paths.csv, made by 08_manual_sheets.py).

Structural and data checks need no API calls and are written first; --no-judge stops after them.
Outputs: results/06_paths.json, results/06_paths.csv
"""
import argparse
import os

import pandas as pd

from common import RESULTS, build_kb, gemini_json, save_json

from agents import AgentCoordinator
from graph_store import norm

ap = argparse.ArgumentParser()
ap.add_argument('--judge', default='gemini-3.5-flash')
ap.add_argument('--sample', type=int, default=30)
ap.add_argument('--batch', type=int, default=10)
ap.add_argument('--no-judge', action='store_true')
args = ap.parse_args()
JUDGE_SYS = 'You check links in an e-commerce knowledge graph. Be strict and consistent. Return only JSON.'


import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location('gen', os.path.join(os.path.dirname(__file__), '04_ablation_generate.py'))
src = open(spec.origin, encoding='utf-8').read()
QUESTIONS = eval(src[src.index('QUESTIONS = [') + len('QUESTIONS = '):src.index(']\nMODES') + 1])  # reuse the same list

kb, _ = build_kb()
coord = AgentCoordinator(kb, type('NoLLM', (), {'available': False})(), lambda: {'focus_brand': None})
kg, rag = kb.graph, coord.rag
rv = kb.reviews.set_index('rid')
pr = kb.products.set_index('pid')
docs_by_node = {d['node']: d for d in kb.store.docs}


def chain_for(node):  # copy of GraphRAGEngine.retrieve step 4 that keeps node ids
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
    return chain


rows = []
for qid, q in QUESTIONS:
    keys = coord.route(q)
    doc_kinds = coord.agents[keys[0]].doc_kinds if len(keys) == 1 else None
    ctx = rag.retrieve(q, doc_kinds=doc_kinds)
    returned = set(ctx['paths'])
    # the first five snippets are the ones paths are built from; recover their node ids by text
    hits = rag.kb.store.search(rag.kb.embedder.encode([q])[0], top_k=16, kinds=doc_kinds or ('review', 'product', 'record'), min_score=0.15)
    substantive = [d for d in hits if len(d['text']) >= 40]
    snippets = (substantive + [d for d in hits if len(d['text']) < 40])[:8]
    for i, d in enumerate(snippets[:5]):
        ch = chain_for(d['node'])
        if len(ch) < 2:
            continue
        text = kg.path_text(ch)
        rels, structural = [], True
        for a, b in zip(ch, ch[1:]):
            if kg.g.has_edge(a, b):
                rels.append(kg.g.edges[a, b]['rel'])
            elif kg.g.has_edge(b, a):
                rels.append(kg.g.edges[b, a]['rel'] + '(rev)')
            else:
                structural = False
        data_ok, review_text, product_title, feature_label = True, None, None, None
        for a, b, rel in zip(ch, ch[1:], rels):
            if rel == 'ABOUT' and a.startswith('review:'):
                r = rv.loc[a[len('review:'):]]
                review_text = r['full_text']
                product_title = kg.node(b)['label']
                data_ok &= (b == 'product:' + str(r['pid']))
            if rel == 'OFFERED_BY':
                pid = a[len('product:'):]
                p = pr.loc[pid] if a.startswith('product:') and pid in pr.index else None
                if isinstance(p, pd.DataFrame):
                    p = p.iloc[0]
                data_ok &= p is not None and bool(p['brand']) and ('brand:' + norm(p['brand'])) == b
            if rel == 'MENTIONS' and a.startswith('review:'):
                r = rv.loc[a[len('review:'):]]
                review_text = r['full_text']
                feature_label = kg.node(b)['label']
                data_ok &= (b == 'feature:' + norm(r['topic']))
        if d['node'].startswith('product:'):
            product_title = kg.node(d['node'])['label']
        rows.append({'qid': qid, 'question': q, 'snippet': f'S{i + 1}', 'start_kind': d['kind'], 'path': text,
                     'returned_to_user': text in returned, 'relations': '>'.join(rels), 'structural_ok': structural,
                     'data_ok': bool(data_ok), 'review_text': (review_text or '')[:600],
                     'product_title': product_title, 'feature': feature_label, 'evidence_text': d['text'][:600]})

df = pd.DataFrame(rows)
df.insert(0, 'path_id', [f'P{i + 1:03d}' for i in range(len(df))])
sample_ids = set(df.sample(min(args.sample, len(df)), random_state=42).path_id)
df['in_sample'] = df.path_id.isin(sample_ids)
for k in ('product_consistent', 'feature_consistent', 'relevant_to_question', 'reason'):
    df['judge_' + k] = None


def rate(col, d=None):
    s = (df if d is None else d)[col].dropna()
    s = s[s.isin([True, False])]
    return f'{int(s.sum())}/{len(s)}'


def write():
    df.to_csv(os.path.join(RESULTS, '06_paths.csv'), index=False)
    smp = df[df.in_sample]
    save_json('06_paths.json', {
        'paths_checked': int(len(df)), 'questions': int(df.qid.nunique()),
        'paths_also_returned_to_user': int(df.returned_to_user.sum()),
        'relation_patterns': df.relations.value_counts().to_dict(),
        'structural_ok': rate('structural_ok'), 'data_ok': rate('data_ok'),
        'judge_model': None if args.no_judge else args.judge, 'judge_sample_size': int(len(smp)),
        'judge_product_consistent': rate('judge_product_consistent', smp),
        'judge_feature_consistent': rate('judge_feature_consistent', smp),
        'judge_relevant_to_question': rate('judge_relevant_to_question', smp),
    })


write()  # offline checks are saved before any API call
if not args.no_judge:
    smp = df[df.in_sample]
    for start in range(0, len(smp), args.batch):
        chunk = smp.iloc[start:start + args.batch]
        items = []
        for r in chunk.itertuples():
            items.append(f"--- {r.path_id} ---\nQUESTION: {r.question}\nGRAPH PATH: {r.path}\n"
                         f"EVIDENCE TEXT AT THE START OF THE PATH: {r.evidence_text}\n"
                         + (f"PRODUCT TITLE LINKED BY THE PATH: {r.product_title}\n" if r.product_title else '')
                         + (f"FEATURE LINKED BY THE PATH: {r.feature}\n" if r.feature else ''))
        prompt = ('\n'.join(items) + '\nFor EACH path above return: "product_consistent" (true/false: is the evidence '
                  'text consistent with the linked product title; null if no product hop), "feature_consistent" '
                  '(true/false: does the text discuss the linked feature; null if no feature hop), '
                  '"relevant_to_question" (true/false), "reason" (short).\n'
                  'Return JSON: {"items": [{"path_id": "P001", "product_consistent": true, "feature_consistent": null, '
                  '"relevant_to_question": true, "reason": "..."}]}')
        out = gemini_json(args.judge, JUDGE_SYS, prompt) or {}
        got = {it.get('path_id'): it for it in out.get('items', [])}
        for i in chunk.index:
            j = got.get(df.at[i, 'path_id'], {})
            for k in ('product_consistent', 'feature_consistent', 'relevant_to_question', 'reason'):
                df.at[i, 'judge_' + k] = j.get(k)
        print('judged paths', start + len(chunk), '/', len(smp), flush=True)
        write()
