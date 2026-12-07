"""C1 retrieval ablation (+ B1 example query): generate answers with three retrieval modes.

  hybrid      : the paper's GraphRAGEngine.retrieve, unchanged (vector search + entity linking + graph expansion)
  vector_only : FAISS search over reviews/products only (same k, threshold 0.15, 40-char preference);
                no entity linking, no graph expansion, so no entity facts and no reasoning paths
  graph_only  : entity linking (names in the question + entity-vector search, threshold 0.3) and the same
                bounded graph expansion (2 hops, fan-out 10, 200 nodes); evidence = review/product nodes reached
                by the expansion (fewest hops first, 40-char preference); no document vector search

Routing, agents, prompt, LLM (config.GEMINI_MODEL, temperature 0.3 as in llm.py) and all parameters are identical
across modes; only coordinator.rag is swapped. Each record keeps the exact prompt sent to the model.

Resumable: results/04_generations.jsonl is appended to, finished (question, mode) pairs are skipped.
"""
import json
import os
import time

from common import RESULTS, build_kb

import config
from agents import AgentCoordinator
from graphrag import ENTITY_KINDS, GraphRAGEngine
from llm import GeminiLLM

QUESTIONS = [  # 20 from routing_questions.csv (4 per agent) + the Section 5.6 example query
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
MODES = ('hybrid', 'vector_only', 'graph_only')
OUT = os.path.join(RESULTS, '04_generations.jsonl')


class VectorOnlyEngine(GraphRAGEngine):
    def retrieve(self, question, doc_kinds=None, top_k=8):
        kb = self.kb
        qv = kb.embedder.encode([question])[0]
        kinds = doc_kinds or ('review', 'product', 'record')
        hits = kb.store.search(qv, top_k=top_k * 2, kinds=kinds, min_score=0.15)
        substantive = [d for d in hits if len(d['text']) >= 40]
        snippets = (substantive + [d for d in hits if len(d['text']) < 40])[:top_k]
        return {'snippets': [{'ref': f'S{i + 1}', 'kind': d['kind'], 'text': d['text'], 'score': round(d['score'], 3),
                              'meta': {k: v for k, v in d['meta'].items() if v not in (None, '')}}
                             for i, d in enumerate(snippets)],
                'entities': [], 'paths': [], 'seeds': []}


class GraphOnlyEngine(GraphRAGEngine):
    def __init__(self, kb):
        super().__init__(kb)
        self.docs_by_node = {d['node']: d for d in kb.store.docs}

    def retrieve(self, question, doc_kinds=None, top_k=8):
        kb = self.kb
        qv = kb.embedder.encode([question])[0]
        linked = kb.store.search(qv, top_k=6, kinds=ENTITY_KINDS, min_score=0.3)
        seeds = list(dict.fromkeys(self._name_mentions(question) + [d['node'] for d in linked]))
        reached = self.kg.expand(seeds, max_hops=2, fanout=10, max_nodes=200)
        kinds = doc_kinds or ('review', 'product', 'record')
        cand = [self.docs_by_node[n] for n, _ in sorted(reached.items(), key=lambda kv: kv[1][0])
                if n in self.docs_by_node and self.docs_by_node[n]['kind'] in kinds]
        substantive = [d for d in cand if len(d['text']) >= 40]
        snippets = [dict(d, score=float('nan')) for d in (substantive + [d for d in cand if len(d['text']) < 40])[:top_k]]
        entities = []
        for n, (hops, _) in sorted(reached.items(), key=lambda kv: kv[1][0]):
            d = self.kg.node(n)
            if d['type'] in ('Feature', 'Brand', 'Trend', 'Product', 'Period') and len(entities) < 15:
                entities.append({'id': n, 'type': d['type'], 'label': d['label'], 'hops': hops, 'facts': self.kg.describe(n)})
        paths = self._paths(snippets, seeds)
        return {'snippets': [{'ref': f'S{i + 1}', 'kind': d['kind'], 'text': d['text'], 'score': None,
                              'meta': {k: v for k, v in d['meta'].items() if v not in (None, '')}}
                             for i, d in enumerate(snippets)],
                'entities': entities, 'paths': paths, 'seeds': [self.kg.node(s)['label'] for s in seeds]}

    def _paths(self, snippets, seeds):  # identical logic to GraphRAGEngine.retrieve step 4
        paths = []
        for doc in snippets[:5]:
            node = doc['node']
            chain = [node]
            for nb, rel, direction in self.kg.neighbors(node):
                if rel == 'WROTE' and direction == 'in':
                    chain = [nb, node]
                    break
            for rel_target in ('ABOUT', 'MENTIONS', 'OFFERED_BY'):
                nxt = [nb for nb, rel, direction in self.kg.neighbors(chain[-1]) if rel == rel_target and direction == 'out']
                if nxt:
                    chain.append(nxt[0])
            last = chain[-1]
            if self.kg.node(last)['type'] == 'Feature':
                extra = [nb for nb, rel, _ in self.kg.neighbors(last) if rel in ('AFFECTS', 'SIMILAR_TO')]
                if extra:
                    chain.append(extra[0])
            if len(chain) > 1:
                paths.append(self.kg.path_text(chain))
        for s in seeds[:4]:
            for nb, rel, _ in self.kg.neighbors(s, limit=40):
                if self.kg.node(nb)['type'] in ('Trend', 'Brand', 'Feature') and rel in ('AFFECTS', 'RELATES_TO', 'SIMILAR_TO'):
                    paths.append(self.kg.path_text([s, nb]))
                    break
        return list(dict.fromkeys(paths))[:8]


class RecordingLLM(GeminiLLM):
    last = None

    def stream(self, system_prompt, history, user_message, temperature=0.3):
        self.last = {'system': system_prompt, 'user': user_message, 'temperature': temperature}
        yield from super().stream(system_prompt, history, user_message, temperature)


done = set()
if os.path.exists(OUT):
    for line in open(OUT, encoding='utf-8'):
        r = json.loads(line)
        if not r.get('error'):
            done.add((r['qid'], r['mode']))

kb, _ = build_kb()
llm = RecordingLLM()
assert llm.available, llm.error
coord = AgentCoordinator(kb, llm, lambda: {'focus_brand': None})
engines = {'hybrid': coord.rag, 'vector_only': VectorOnlyEngine(kb), 'graph_only': GraphOnlyEngine(kb)}
for e in engines.values():
    e.retrieve('warm up')

for qid, q in QUESTIONS:
    for mode in MODES:
        if (qid, mode) in done:
            continue
        eng = engines[mode]
        keys = coord.route(q)
        doc_kinds = coord.agents[keys[0]].doc_kinds if len(keys) == 1 else None
        t = time.perf_counter()
        eng.retrieve(q, doc_kinds=doc_kinds)
        retrieval_ms = (time.perf_counter() - t) * 1000
        coord.rag = eng
        rec = None
        for attempt in range(4):
            t0 = time.perf_counter()
            meta, tokens, first = None, [], None
            for ev, payload in coord.respond(q, 'auto', []):
                if ev == 'meta':
                    meta = payload
                elif ev == 'token':
                    first = first or time.perf_counter() - t0
                    tokens.append(payload)
            answer = ''.join(tokens)
            failed = answer.startswith('> Gemini request failed')
            rec = {'qid': qid, 'question': q, 'mode': mode, 'model': config.GEMINI_MODEL, 'agents': meta['agent_keys'],
                   'retrieval_ms': round(retrieval_ms, 1), 'first_token_s': round(first or 0, 2),
                   'total_s': round(time.perf_counter() - t0, 2), 'answer': answer,
                   'sources': meta['sources'], 'paths': meta['paths'], 'entities': meta['entities'],
                   'prompt': llm.last, 'error': answer[:300] if failed else None, 'attempt': attempt + 1,
                   'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')}
            if not failed:
                break
            print('LLM failure, retrying in 60 s:', answer[:200], flush=True)
            time.sleep(60)
        with open(OUT, 'a', encoding='utf-8') as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + '\n')
        print(f"{qid} {mode}: {rec['total_s']} s, {len(rec['sources'])} snippets, {len(rec['paths'])} paths"
              + (' ERROR' if rec['error'] else ''), flush=True)
coord.rag = engines['hybrid']
print('done')
