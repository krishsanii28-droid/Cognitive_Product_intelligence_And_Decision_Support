"""In-memory knowledge graph (NetworkX) of customers, reviews, products, brands/competitors,
product features (topics), market trends and time periods."""
import re
from collections import deque

import networkx as nx


def norm(value):
    return re.sub(r'[^a-z0-9]+', '_', str(value).lower()).strip('_')[:80] or 'unknown'


class KnowledgeGraph:
    # Relationship labels as shown in explanation paths
    REL_TEXT = {
        'WROTE': 'wrote', 'ABOUT': 'is about', 'OFFERED_BY': 'is offered by', 'MENTIONS': 'mentions',
        'HAS_FEATURE': 'has feature', 'AFFECTS': 'affects', 'IN_PERIOD': 'observed in', 'RELATES_TO': 'relates to',
        'SIMILAR_TO': 'is similar to', 'COMPETES_WITH': 'competes with',
    }

    def __init__(self):
        self.g = nx.DiGraph()

    # -- construction -------------------------------------------------------
    def add_node(self, node_id, node_type, label, **attrs):
        if node_id in self.g:
            self.g.nodes[node_id].update({k: v for k, v in attrs.items() if v is not None})
        else:
            self.g.add_node(node_id, type=node_type, label=str(label), **attrs)
        return node_id

    def add_edge(self, src, dst, rel, **attrs):
        if src in self.g and dst in self.g and src != dst:
            if self.g.has_edge(src, dst):
                data = self.g.edges[src, dst]
                data['weight'] = data.get('weight', 1) + attrs.pop('weight', 1)
                data.update(attrs)
            else:
                self.g.add_edge(src, dst, rel=rel, weight=attrs.pop('weight', 1), **attrs)

    # -- queries ------------------------------------------------------------
    def node(self, node_id):
        return self.g.nodes[node_id] if node_id in self.g else None

    def nodes_of_type(self, node_type):
        return [n for n, d in self.g.nodes(data=True) if d.get('type') == node_type]

    def neighbors(self, node_id, rel=None, node_type=None, limit=None):
        """Undirected neighbourhood; returns (neighbor_id, rel, direction) sorted by edge weight."""
        if node_id not in self.g:
            return []
        out = []
        for _, v, d in self.g.out_edges(node_id, data=True):
            out.append((v, d['rel'], 'out', d.get('weight', 1)))
        for u, _, d in self.g.in_edges(node_id, data=True):
            out.append((u, d['rel'], 'in', d.get('weight', 1)))
        if rel:
            out = [o for o in out if o[1] == rel]
        if node_type:
            out = [o for o in out if self.g.nodes[o[0]].get('type') == node_type]
        out.sort(key=lambda o: -o[3])
        return [(n, r, direction) for n, r, direction, _ in (out[:limit] if limit else out)]

    def expand(self, seeds, max_hops=2, fanout=12, max_nodes=150):
        """Bounded breadth-first expansion from seed nodes. Returns {node: (hops, parent)}."""
        visited = {s: (0, None) for s in seeds if s in self.g}
        queue = deque(visited.keys())
        while queue and len(visited) < max_nodes:
            cur = queue.popleft()
            hops = visited[cur][0]
            if hops >= max_hops:
                continue
            # Skip expanding very high-degree hubs beyond the first hop (e.g. a brand with 5,000 reviews)
            for nb, _, _ in self.neighbors(cur, limit=fanout):
                if nb not in visited:
                    visited[nb] = (hops + 1, cur)
                    queue.append(nb)
                    if len(visited) >= max_nodes:
                        break
        return visited

    def describe(self, node_id, max_label=60):
        """One-line summary `Type(label, key stats)`. Pass max_label=None to keep the full label."""
        d = self.g.nodes[node_id]
        label = d.get('label', node_id)
        if max_label and len(label) > max_label:
            label = label[:max_label - 3] + '...'
        bits = []
        for key in ('rating', 'sentiment', 'reviews', 'avg_sentiment', 'avg_rating', 'price', 'avg_price',
                    'market_share', 'impact', 'volume', 'momentum', 'revenue'):
            if d.get(key) is not None:
                val = d[key]
                bits.append(f'{key.replace("_", " ")}: {round(val, 2) if isinstance(val, float) else val}')
        return f"{d.get('type')}({label}{', ' + ', '.join(bits[:3]) if bits else ''})"

    def stats_of(self, node_id):
        """Numeric attributes shown with a node (rating, sentiment, reviews, price, ...)."""
        d = self.g.nodes[node_id]
        out = {}
        for key in ('rating', 'sentiment', 'reviews', 'avg_sentiment', 'avg_rating', 'price', 'avg_price',
                    'market_share', 'impact', 'volume', 'revenue'):
            if d.get(key) is not None:
                out[key] = round(d[key], 3) if isinstance(d[key], float) else d[key]
        return out

    def node_info(self, node_id):
        d = self.g.nodes[node_id]
        return {'id': node_id, 'type': d.get('type'), 'label': d.get('label', node_id), 'stats': self.stats_of(node_id)}

    def edge_between(self, a, b):
        """(rel, direction) of the edge joining a and b, direction 'out' when a -> b."""
        if self.g.has_edge(a, b):
            return self.g.edges[a, b]['rel'], 'out'
        if self.g.has_edge(b, a):
            return self.g.edges[b, a]['rel'], 'in'
        return None, None

    def path_text(self, path):
        parts = [self.describe(path[0])]
        for a, b in zip(path, path[1:]):
            if self.g.has_edge(a, b):
                parts.append(f"--[{self.g.edges[a, b]['rel']}]-->")
            else:
                parts.append(f"<--[{self.g.edges[b, a]['rel']}]--")
            parts.append(self.describe(b))
        return ' '.join(parts)

    def path_between(self, src, dst, cutoff=3):
        try:
            return nx.shortest_path(self.g.to_undirected(as_view=True), src, dst)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None

    def stats(self):
        counts = {}
        for _, d in self.g.nodes(data=True):
            counts[d.get('type')] = counts.get(d.get('type'), 0) + 1
        return {'nodes': self.g.number_of_nodes(), 'edges': self.g.number_of_edges(), 'by_type': counts}
