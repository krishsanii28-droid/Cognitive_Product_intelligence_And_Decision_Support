"""
GraphRAG retrieval:
 1. Embed the question and retrieve semantically similar documents from the FAISS index.
 2. Link the question to graph entities (features, brands, trends, products) by vector
    similarity and by exact name mentions.
 3. Expand those seed nodes through the knowledge graph (bounded 2-hop traversal).
 4. Return evidence snippets, entity facts and human-readable reasoning paths.
"""
import re

ENTITY_KINDS = ('feature', 'brand', 'trend')


class GraphRAGEngine:
    def __init__(self, kb):
        self.kb = kb
        self.kg = kb.graph

    def _name_mentions(self, question):
        q = question.lower()
        hits = []
        for ntype in ('Brand', 'Feature', 'Trend', 'Product'):
            for n in self.kg.nodes_of_type(ntype):
                label = self.kg.node(n)['label'].lower()
                if 3 <= len(label) <= 60 and re.search(r'\b' + re.escape(label) + r'\b', q):
                    hits.append(n)
        return hits[:10]

    def retrieve(self, question, doc_kinds=None, top_k=8):
        kb = self.kb
        if kb.store is None or len(kb.store) == 0:
            return {'snippets': [], 'entities': [], 'paths': [], 'seeds': []}
        qv = kb.embedder.encode([question])[0]

        # 1. Evidence documents
        evidence_kinds = doc_kinds or ('review', 'product', 'record')
        hits = kb.store.search(qv, top_k=top_k * 2, kinds=evidence_kinds, min_score=0.15)
        substantive = [d for d in hits if len(d['text']) >= 40]
        snippets = (substantive + [d for d in hits if len(d['text']) < 40])[:top_k]

        # 2. Entity linking
        linked = kb.store.search(qv, top_k=6, kinds=ENTITY_KINDS, min_score=0.3)
        seeds = list(dict.fromkeys(self._name_mentions(question) + [d['node'] for d in linked]))
        doc_seeds = [d['node'] for d in snippets]

        # 3. Graph expansion from entity seeds and from evidence documents
        reached = self.kg.expand(seeds + doc_seeds, max_hops=2, fanout=10, max_nodes=200)

        # Entities worth reporting: features / brands / trends / products reached by the traversal
        entities = []
        for n, (hops, _) in sorted(reached.items(), key=lambda kv: kv[1][0]):
            d = self.kg.node(n)
            if d['type'] in ('Feature', 'Brand', 'Trend', 'Product', 'Period') and len(entities) < 15:
                entities.append({'id': n, 'type': d['type'], 'label': d['label'], 'hops': hops,
                                 'facts': self.kg.describe(n)})

        # 4. Explanation paths: from each evidence document up to the entities it connects to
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
            # Feature -> trend or brand that relates to it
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
        paths = list(dict.fromkeys(paths))[:8]

        return {
            'snippets': [{'ref': f'S{i + 1}', 'kind': d['kind'], 'text': d['text'], 'score': round(d['score'], 3),
                          'meta': {k: v for k, v in d['meta'].items() if v not in (None, '')}}
                         for i, d in enumerate(snippets)],
            'entities': entities,
            'paths': paths,
            'seeds': [self.kg.node(s)['label'] for s in seeds],
        }

    @staticmethod
    def to_prompt(ctx):
        lines = []
        if ctx['snippets']:
            lines.append('Retrieved evidence (vector search):')
            for s in ctx['snippets']:
                meta = ', '.join(f'{k}={v}' for k, v in s['meta'].items())
                lines.append(f"[{s['ref']}] ({s['kind']}; {meta}) {s['text']}")
        if ctx['entities']:
            lines.append('\nKnowledge-graph entities reached:')
            lines.extend(f"- {e['facts']}" for e in ctx['entities'])
        if ctx['paths']:
            lines.append('\nGraph reasoning paths:')
            lines.extend(f'- {p}' for p in ctx['paths'])
        return '\n'.join(lines) or 'No relevant evidence was retrieved.'
