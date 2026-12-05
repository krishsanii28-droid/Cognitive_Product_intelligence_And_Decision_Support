"""
GraphRAG retrieval:
 1. Embed the question and retrieve semantically similar documents from the FAISS index.
 2. Link the question to graph entities (features, brands, trends, products) by vector
    similarity and by exact name mentions.
 3. Expand those seed nodes through the knowledge graph (bounded 2-hop traversal).
 4. Return evidence snippets, each with its own graph path (customer -> review -> feature [-> trend],
    review -> product -> brand, brand -> feature), entity facts, and seed paths tagged with the
    snippets they support.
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
                # (?<!\w) / (?!\w) rather than \b so labels ending in punctuation ("The Curly Co.") still match
                if 3 <= len(label) <= 60 and re.search(r'(?<!\w)' + re.escape(label) + r'(?!\w)', q):
                    hits.append(n)
        return hits[:10]

    def retrieve(self, question, doc_kinds=None, top_k=8):
        kb = self.kb
        if kb.store is None or len(kb.store) == 0:
            return {'snippets': [], 'entities': [], 'paths': [], 'seed_paths': [], 'seeds': [], 'seed_entities': []}
        qv = kb.embedder.encode([question])[0]

        # 1. Evidence documents
        evidence_kinds = doc_kinds or ('review', 'product', 'record')
        hits = kb.store.search(qv, top_k=top_k * 2, kinds=evidence_kinds, min_score=0.15)
        substantive = [d for d in hits if len(d['text']) >= 40]
        snippets = (substantive + [d for d in hits if len(d['text']) < 40])[:top_k]

        # 2. Entity linking
        linked = kb.store.search(qv, top_k=6, kinds=ENTITY_KINDS, min_score=0.3)
        mentioned = self._name_mentions(question)
        linked_score = {d['node']: d['score'] for d in linked}
        seeds = list(dict.fromkeys(mentioned + [d['node'] for d in linked]))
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

        # 4. Evidence paths: one per snippet, tied to its [S#] ref. A review fans out into the customer who
        #    wrote it, the feature it mentions and the product/brand it is about, so each path shows which
        #    feature the evidence speaks to.
        out_snippets, paths = [], []
        for i, d in enumerate(snippets):
            ref = f'S{i + 1}'
            ev = self.evidence_path(d['node'])
            out_snippets.append({'ref': ref, 'kind': d['kind'], 'text': d['text'], 'score': round(d['score'], 3),
                                 'node': d['node'],
                                 'meta': {k: v for k, v in d['meta'].items() if v not in (None, '')},
                                 'evidence': ev})
            if ev['text']:
                paths.append(f'[{ref}] ' + ev['text'])

        # 5. Seed paths: how the entities linked from the question connect, and which snippets they support
        seed_info = [{**self.kg.node_info(s), 'how': 'named in question' if s in mentioned
                      else f"semantic match ({linked_score.get(s, 0):.2f})"} for s in seeds]
        seed_paths = []
        for s in seeds[:4]:
            for nb, rel, _ in self.kg.neighbors(s, limit=40):
                if self.kg.node(nb)['type'] in ('Trend', 'Brand', 'Feature') and rel in ('AFFECTS', 'RELATES_TO', 'SIMILAR_TO'):
                    supports = [sn['ref'] for sn in out_snippets
                                if {s, nb} & {e['id'] for e in sn['evidence']['entities']}]
                    seed_paths.append({'nodes': [self.kg.node_info(s), self.kg.node_info(nb)],
                                       'hops': [self._hop(s, nb)], 'text': self.kg.path_text([s, nb]),
                                       'supports': supports})
                    break
        for sp in seed_paths:
            tail = f" (supports {', '.join(sp['supports'])})" if sp['supports'] else ' (no retrieved snippet on this path)'
            paths.append(sp['text'] + tail)

        return {
            'snippets': out_snippets,
            'entities': entities,
            'paths': list(dict.fromkeys(paths)),
            'seed_paths': seed_paths,
            'seeds': [self.kg.node(s)['label'] for s in seeds],
            'seed_entities': seed_info,
        }

    # -- evidence paths --------------------------------------------------------
    def _hop(self, a, b):
        """Edge between a and b in its stored direction, with its aggregate attributes where present."""
        rel, direction = self.kg.edge_between(a, b)
        src, dst = (a, b) if direction == 'out' else (b, a)
        attrs = self.kg.g.edges[src, dst]
        hop = {'src': src, 'rel': rel, 'dst': dst}
        if rel == 'RELATES_TO' and attrs.get('avg_sentiment') is not None:
            hop['reviews'] = int(attrs.get('weight', 0))
            hop['avg_sentiment'] = round(float(attrs['avg_sentiment']), 3)
        return hop

    def _first(self, node, rel, direction='out'):
        for nb, _, dr in self.kg.neighbors(node, rel=rel):
            if dr == direction:
                return nb
        return None

    def evidence_path(self, node):
        """Graph path(s) explaining one evidence document: chains of node ids, the directed hops,
        node details, the entities touched and a readable text form."""
        kg = self.kg
        if kg.node(node) is None:
            return {'chains': [], 'hops': [], 'nodes': {}, 'entities': [], 'text': ''}
        ntype = kg.node(node)['type']
        chains = []
        if ntype == 'Review':
            customer = self._first(node, 'WROTE', 'in')
            feature = self._first(node, 'MENTIONS')
            product = self._first(node, 'ABOUT')
            brand = self._first(product, 'OFFERED_BY') if product else None
            first = ([customer] if customer else []) + [node]
            if feature:
                first.append(feature)
                trend = self._first(feature, 'AFFECTS', 'in')
                if trend:
                    first.append(trend)
            chains.append(first)
            if product:
                chains.append([node, product] + ([brand] if brand else []))
            if brand and feature and kg.g.has_edge(brand, feature):
                chains.append([brand, feature])
        elif ntype == 'Product':
            brand = self._first(node, 'OFFERED_BY')
            if brand:
                chains.append([node, brand])
            feats = [nb for nb, _, dr in kg.neighbors(node, rel='HAS_FEATURE') if dr == 'out'][:2]
            chains.extend([node, f] for f in feats)
        else:
            linked = [nb for nb, _, dr in kg.neighbors(node, limit=20) if dr == 'out'][:3]
            chains.extend([node, nb] for nb in linked)
        chains = [c for c in chains if len(c) > 1]
        hops, seen = [], set()
        for c in chains:
            for a, b in zip(c, c[1:]):
                key = frozenset((a, b))
                if key not in seen:
                    seen.add(key)
                    hops.append(self._hop(a, b))
        ids = list(dict.fromkeys(n for c in chains for n in c))
        nodes = {n: kg.node_info(n) for n in ids}
        entities = [nodes[n] for n in ids if nodes[n]['type'] in ('Feature', 'Brand', 'Product', 'Trend')]
        text = '; '.join(kg.path_text(c) for c in chains)
        return {'chains': chains, 'hops': hops, 'nodes': nodes, 'entities': entities, 'text': text}

    @staticmethod
    def to_prompt(ctx):
        lines = []
        if ctx['snippets']:
            lines.append('Retrieved evidence (vector search):')
            for s in ctx['snippets']:
                meta = ', '.join(f'{k}={v}' for k, v in s['meta'].items())
                lines.append(f"[{s['ref']}] ({s['kind']}; {meta}) {s['text']}")
                if s.get('evidence', {}).get('text'):
                    lines.append(f"    graph path of [{s['ref']}]: {s['evidence']['text']}")
        if ctx['entities']:
            lines.append('\nKnowledge-graph entities reached:')
            lines.extend(f"- {e['facts']}" for e in ctx['entities'])
        if ctx.get('seed_paths'):
            lines.append('\nGraph paths from entities linked to the question:')
            for p in ctx['seed_paths']:
                sup = ', '.join(f'[{r}]' for r in p['supports']) or 'no retrieved snippet'
                lines.append(f"- {p['text']} (supports {sup})")
        return '\n'.join(lines) or 'No relevant evidence was retrieved.'
