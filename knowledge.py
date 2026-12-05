"""
Knowledge base: turns every ingested dataset into canonical tables, enriches them
(sentiment, product-feature topics, review<->product links), and builds the
knowledge graph and the vector index used by GraphRAG and the agents.
"""
import logging
import re
from datetime import datetime

import numpy as np
import pandas as pd

import config
import ingest
from graph_store import KnowledgeGraph, norm
from vector_store import Embedder, VectorStore

log = logging.getLogger(__name__)

# Words that carry sentiment or no product meaning; removed when labelling topics
TOPIC_STOPWORDS = {
    'product', 'products', 'great', 'good', 'love', 'like', 'just', 'really', 'use', 'used', 'using', 'one', 'would',
    'get', 'got', 'well', 'also', 'work', 'works', 'worked', 'very', 'much', 'nice', 'best', 'bad', 'little', 'bit',
    'buy', 'bought', 'item', 'thing', 'things', 'even', 'make', 'made', 'time', 'recommend', 'loves', 'happy',
    'amazing', 'excellent', 'perfect', 'awesome', 'don', 'didn', 'doesn', 've', 'im', 'it', 'way', 'think', 'try',
    'tried', 'want', 'still', 'know', 'better', 'quality', 'stars', 'star', 'review', 'definitely', 'say', 'lot',
    'need', 'bought', 'purchase', 'purchased', 'order', 'ordered', 'received', 'came', 'go', 'going', 'new',
}


def _to_num(series):
    return pd.to_numeric(series, errors='coerce')


def _str_col(df, col):
    """String version of a column with missing values as None (NaN is truthy, None is not)."""
    s = df[col]
    return s.astype(str).astype(object).where(s.notna(), None)


def _clip_text(value, n=600):
    s = '' if value is None or (isinstance(value, float) and np.isnan(value)) else str(value)
    return s if len(s) <= n else s[:n] + '...'


def _vader():
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    return SentimentIntensityAnalyzer()


def _normalise_sentiment(series):
    s = _to_num(series)
    lo, hi = s.min(), s.max()
    if pd.isna(lo):
        return s
    if lo >= 0 and hi <= 1:
        return s * 2 - 1
    if lo < -1 or hi > 1:
        return (s - s.mean()) / max(s.abs().max(), 1e-9)
    return s


class KnowledgeBase:
    def __init__(self):
        self.reviews = pd.DataFrame()
        self.products = pd.DataFrame()
        self.sales = pd.DataFrame()
        self.trends = pd.DataFrame()
        self.customer_sets = []   # [(entry, df)] datasets with a churn label
        self.generic_sets = []    # [(entry, df)]
        self.topics = pd.DataFrame()
        self.rating_scale = 5
        self.graph = KnowledgeGraph()
        self.store = None
        self.embedder = None
        self.topic_source = None
        self.datasets = []
        self.built_at = None
        self.notes = []
        self.topic_info = {}

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------
    def build(self, entries, progress=lambda msg: None, llm=None):
        """Build everything. `llm` (optional) is used once to give the review groups readable names."""
        self.datasets = [e for e in entries if e['status'] == 'ready']
        progress('Loading datasets')
        frames = {k: [] for k in ingest.KINDS}
        for e in self.datasets:
            frames[e['kind']].append((e, ingest.load_frame(e['id'])))

        self.embedder = Embedder.get()
        self._build_reviews(frames['reviews'], progress)
        self._build_products(frames['products'])
        self._link_reviews_to_products(frames['reviews'], frames['products'])
        self._build_sales(frames['sales'])
        self._build_trends(frames['trends'])
        self.customer_sets = frames['customers']
        self.generic_sets = frames['generic']
        progress('Discovering product features (topic modelling)')
        self._build_topics(progress)
        self._name_topics(llm, progress)
        progress('Building knowledge graph')
        self._build_graph()
        progress('Building vector index')
        self._build_vectors(progress)
        self.built_at = datetime.now().isoformat(timespec='seconds')
        return self

    def _build_reviews(self, sets, progress):
        rows = []
        for e, df in sets:
            r = e['roles']
            out = pd.DataFrame(index=df.index)
            out['ds'] = e['id']
            out['row'] = df.index
            for role in ('text', 'title', 'customer', 'product', 'brand', 'category'):
                out[role] = _str_col(df, r[role]) if role in r else None
            out['rating'] = _to_num(df[r['rating']]) if 'rating' in r else np.nan
            out['date'] = ingest.parse_dates(df[r['date']]) if 'date' in r else pd.NaT
            out['given_sentiment'] = _normalise_sentiment(df[r['sentiment']]) if 'sentiment' in r else np.nan
            rows.append(out)
        if not rows:
            self.reviews = pd.DataFrame()
            return
        rv = pd.concat(rows, ignore_index=True)
        rv['text'] = rv['text'].fillna('').str.replace(r'<[^>]+>', ' ', regex=True).str.replace(r'\s+', ' ', regex=True)
        for col in ('title', 'customer', 'product', 'brand', 'category'):
            rv[col] = rv[col].astype(object).where(rv[col].notna(), None)
        rv['full_text'] = (rv['title'].fillna('') + '. ' + rv['text']).str.strip('. ')
        rv['rid'] = [f'{d}:{i}' for d, i in zip(rv['ds'], rv['row'])]
        self.rating_scale = 10 if rv['rating'].max() > 5 else 5

        progress(f'Scoring sentiment for {len(rv):,} reviews (VADER)')
        analyzer = _vader()
        has_text = rv['full_text'].str.len() > 0
        sent = pd.Series(np.nan, index=rv.index)
        sent[has_text] = [analyzer.polarity_scores(t[:2000])['compound'] for t in rv.loc[has_text, 'full_text']]
        # Prefer a sentiment column supplied by the dataset; otherwise text sentiment; otherwise rating
        sent = rv['given_sentiment'].fillna(sent)
        mid = (self.rating_scale + 1) / 2
        sent = sent.fillna((rv['rating'] - mid) / (self.rating_scale - mid))
        rv['sentiment'] = sent.clip(-1, 1)
        self.reviews = rv.drop(columns=['given_sentiment'])

    def _build_products(self, sets):
        rows = []
        for e, df in sets:
            r = e['roles']
            out = pd.DataFrame(index=df.index)
            out['ds'] = e['id']
            for role in ('product', 'title', 'brand', 'category', 'text'):
                out[role] = _str_col(df, r[role]) if role in r else None
            for role in ('price', 'rating', 'rating_count', 'market_share'):
                out[role] = _to_num(df[r[role]]) if role in r else np.nan
            if 'product' not in r:
                out['product'] = out['title'].fillna(out['brand']).fillna('') + f'#{e["id"]}' + out.index.astype(str)
            rows.append(out)
        self.products = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
        if not self.products.empty:
            self.products['pid'] = self.products['product'].astype(str)
            self.products = self.products.drop_duplicates('pid')

    def _link_reviews_to_products(self, review_sets, product_sets):
        """Find the column pair joining reviews to products by value overlap (works for any naming)."""
        if self.reviews.empty or self.products.empty:
            return
        product_ids = set(self.products['pid'])
        link = pd.Series(None, index=self.reviews.index, dtype=object)
        for e, df in review_sets:
            mask = self.reviews['ds'] == e['id']
            best_col, best_overlap = None, 0.0
            for col in df.columns:
                if not ingest.is_text_dtype(df[col]):
                    continue
                vals = df[col].dropna().astype(str)
                if vals.empty:
                    continue
                overlap = vals.isin(product_ids).mean()
                if overlap > best_overlap:
                    best_col, best_overlap = col, overlap
            if best_col and best_overlap >= 0.01:
                vals = df[best_col].astype(str).where(df[best_col].notna())
                link[mask] = vals.reindex(self.reviews.loc[mask, 'row']).values
                self.notes.append(f"Linked reviews in '{e['name']}' to products via column '{best_col}' "
                                  f"({best_overlap:.0%} of reviews matched).")
        self.reviews['pid'] = link.where(link.isin(product_ids))
        lookup = self.products.set_index('pid')
        # Brand is inherited from the product; the product's category is kept separately so it is not
        # mistaken for the product features customers talk about.
        brand = self.reviews['brand'].where(self.reviews['brand'].notna(), self.reviews['pid'].map(lookup['brand']))
        self.reviews['brand'] = brand.astype(object).where(brand.notna(), None)
        self.reviews['product_title'] = self.reviews['pid'].map(lookup['title'])
        self.reviews['product_category'] = self.reviews['pid'].map(lookup['category'])

    def _build_sales(self, sets):
        rows = []
        for e, df in sets:
            r = e['roles']
            out = pd.DataFrame({'date': ingest.parse_dates(df[r['date']])})
            for role in ('revenue', 'units', 'active_customers', 'churn'):
                out[role] = _to_num(df[r[role]]) if role in r else np.nan
            rows.append(out.dropna(subset=['date']))
        if not rows:
            self.sales = pd.DataFrame()
            return
        s = pd.concat(rows)
        s['month'] = s['date'].dt.to_period('M').dt.to_timestamp()
        agg = s.groupby('month').agg(revenue=('revenue', 'sum'), units=('units', 'sum'),
                                     active_customers=('active_customers', 'mean'), churn=('churn', 'mean'))
        for col in ('revenue', 'units'):
            if s[col].isna().all():
                agg[col] = np.nan
        self.sales = agg.reset_index().rename(columns={'month': 'date'})

    def _build_trends(self, sets):
        rows = []
        for e, df in sets:
            r = e['roles']
            out = pd.DataFrame(index=df.index)
            name_col = r.get('trend') or r.get('keywords')
            out['name'] = df[name_col].astype(str)
            out['keywords'] = df[r['keywords']].astype(str) if 'keywords' in r else out['name']
            out['date'] = ingest.parse_dates(df[r['date']]) if 'date' in r else pd.NaT
            out['volume'] = _to_num(df[r['volume']]) if 'volume' in r else np.nan
            out['impact'] = _to_num(df[r['impact']]) if 'impact' in r else np.nan
            out['ds'] = e['id']
            rows.append(out)
        self.trends = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()

    # ------------------------------------------------------------------
    # Topics = product features discussed in reviews
    # ------------------------------------------------------------------
    def _build_topics(self, progress=lambda msg: None):
        rv = self.reviews
        if rv.empty:
            self.topics = pd.DataFrame()
            return
        cat = rv['category']
        if cat.notna().mean() >= 0.8 and 1 < cat.nunique() <= 40:
            rv['topic'] = cat.fillna('Other')
            self.topic_source = 'dataset feature/category column'
        else:
            from sklearn.cluster import MiniBatchKMeans
            texts = rv['full_text'].tolist()
            vecs = self._review_vectors(progress)
            usable = rv['full_text'].str.len() > 3
            k = int(np.clip(round(np.sqrt(usable.sum() / 20)), 2, 15)) if usable.sum() >= 10 else 1
            if k <= 1:
                rv['topic'] = 'General feedback'
            else:
                km = MiniBatchKMeans(n_clusters=k, random_state=42, n_init=3, batch_size=2048)
                labels = np.full(len(rv), -1)
                labels[usable.values] = km.fit_predict(vecs[usable.values])
                names = self._label_clusters(texts, labels, k)
                rv['topic'] = [names.get(l, 'Other') for l in labels]
            self.topic_source = 'embedding clustering (KMeans) with c-TF-IDF labels'
        groups = rv.groupby('topic')
        self.topics = pd.DataFrame({
            'label': groups.size().index,
            'reviews': groups.size().values,
            'avg_sentiment': groups['sentiment'].mean().values,
            'avg_rating': groups['rating'].mean().values,
            'neg_share': groups['sentiment'].apply(lambda s: (s < -0.05).mean()).values,
        })
        self.topics['feature_id'] = ['feature:' + norm(l) for l in self.topics['label']]

    def _name_topics(self, llm, progress):
        """Replace keyword labels ("Price / Expected / Cute") with readable names before the graph and the
        index are built, so every chart, path and answer uses them. Keeps the details of each group."""
        import topic_names
        self.topic_info = {}
        if self.topics.empty:
            return
        progress('Naming review groups')
        info = topic_names.name_topics(self, llm, progress)
        mapping = {k: v['name'] for k, v in info.items()}
        self.reviews['topic'] = self.reviews['topic'].map(lambda t: mapping.get(t, t))
        self.topics['label'] = self.topics['label'].map(lambda t: mapping.get(t, t))
        self.topics['feature_id'] = ['feature:' + norm(l) for l in self.topics['label']]
        self.topic_info = {v['name']: v for v in info.values()}

    def _review_vectors(self, progress=lambda msg: None):
        if getattr(self, '_rv_vecs', None) is None:
            parts = []

            def report(done, total):
                progress(f'Embedding reviews: {done:,} / {total:,} ({self.embedder.backend}; cached after the first build)')
            for ds, grp in self.reviews.groupby('ds', sort=False):
                parts.append((grp.index, self.embedder.encode_cached(f'{ds}_reviews', grp['full_text'].tolist(),
                                                                     progress=report)))
            vecs = np.zeros((len(self.reviews), self.embedder.dim), dtype='float32')
            for idx, v in parts:
                vecs[idx] = v
            self._rv_vecs = vecs
        return self._rv_vecs

    @staticmethod
    def _label_clusters(texts, labels, k):
        from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
        stop = list(ENGLISH_STOP_WORDS | TOPIC_STOPWORDS)
        docs = [' '.join(t for t, l in zip(texts, labels) if l == c) for c in range(k)]
        cv = CountVectorizer(stop_words=stop, ngram_range=(1, 2), min_df=1, max_features=30000,
                             token_pattern=r'(?u)\b[a-zA-Z][a-zA-Z]+\b')
        try:
            tf = cv.fit_transform(docs).toarray().astype(float)
        except ValueError:
            return {c: f'Topic {c + 1}' for c in range(k)}
        terms = np.array(cv.get_feature_names_out())
        avg_words = tf.sum() / k
        idf = np.log(1 + avg_words / np.maximum(tf.sum(axis=0), 1))
        ctfidf = (tf / np.maximum(tf.sum(axis=1, keepdims=True), 1)) * idf
        names, used = {}, set()
        for c in range(k):
            top = [terms[i] for i in ctfidf[c].argsort()[::-1][:6]]
            picked = []
            for t in top:
                if not any(t in p or p in t for p in picked):
                    picked.append(t)
                if len(picked) == 3:
                    break
            name = ' / '.join(picked).title() or f'Topic {c + 1}'
            while name in used:
                name += ' *'
            used.add(name)
            names[c] = name
        return names

    # ------------------------------------------------------------------
    # Knowledge graph
    # ------------------------------------------------------------------
    def _build_graph(self):
        kg = KnowledgeGraph()
        rv, pr = self.reviews, self.products

        for t in self.topics.itertuples():
            kg.add_node(t.feature_id, 'Feature', t.label, reviews=int(t.reviews),
                        avg_sentiment=float(t.avg_sentiment),
                        avg_rating=None if pd.isna(t.avg_rating) else float(t.avg_rating))

        for p in pr.itertuples() if not pr.empty else []:
            pid = 'product:' + str(p.pid)
            kg.add_node(pid, 'Product', p.title or p.pid, price=None if pd.isna(p.price) else float(p.price),
                        rating=None if pd.isna(p.rating) else float(p.rating),
                        market_share=None if pd.isna(p.market_share) else float(p.market_share), ds=p.ds)
            if p.brand:
                bid = kg.add_node('brand:' + norm(p.brand), 'Brand', p.brand)
                kg.add_edge(pid, bid, 'OFFERED_BY')
            if p.category:
                for c in str(p.category).split(', ')[:3]:
                    fid = kg.add_node('feature:' + norm(c), 'Feature', c)
                    kg.add_edge(pid, fid, 'HAS_FEATURE')

        if not rv.empty:
            for r in rv.itertuples():
                nid = 'review:' + r.rid
                kg.add_node(nid, 'Review', _clip_text(r.full_text, 80), sentiment=round(float(r.sentiment), 3),
                            rating=None if pd.isna(r.rating) else float(r.rating), rid=r.rid)
                if r.customer:
                    cid = kg.add_node('customer:' + str(r.customer), 'Customer', r.customer)
                    kg.add_edge(cid, nid, 'WROTE')
                kg.add_edge(nid, 'feature:' + norm(r.topic), 'MENTIONS')
                prod = getattr(r, 'pid', None)
                if isinstance(prod, str):
                    kg.add_edge(nid, 'product:' + prod, 'ABOUT')
                elif r.product:
                    pnode = kg.add_node('product:' + str(r.product), 'Product', r.product)
                    kg.add_edge(nid, pnode, 'ABOUT')
                    if r.brand:
                        bid = kg.add_node('brand:' + norm(r.brand), 'Brand', r.brand)
                        kg.add_edge(pnode, bid, 'OFFERED_BY')
            # Aggregated Brand -> Feature edges with sentiment
            if rv['brand'].notna().any():
                for (brand, topic), grp in rv.dropna(subset=['brand']).groupby(['brand', 'topic']):
                    kg.add_edge('brand:' + norm(brand), 'feature:' + norm(topic), 'RELATES_TO',
                                weight=len(grp), avg_sentiment=float(grp['sentiment'].mean()))

        # Brand statistics
        for bid in kg.nodes_of_type('Brand'):
            prods = [n for n, _, _ in kg.neighbors(bid, rel='OFFERED_BY')]
            prices = [kg.node(p).get('price') for p in prods if kg.node(p).get('price') is not None]
            ratings = [kg.node(p).get('rating') for p in prods if kg.node(p).get('rating') is not None]
            shares = [kg.node(p).get('market_share') for p in prods if kg.node(p).get('market_share') is not None]
            kg.add_node(bid, 'Brand', kg.node(bid)['label'], products=len(prods),
                        avg_price=float(np.mean(prices)) if prices else None,
                        avg_rating=float(np.mean(ratings)) if ratings else None,
                        market_share=float(np.sum(shares)) if shares else None)

        # Trends (market events) linked to features by semantic similarity
        feature_ids = kg.nodes_of_type('Feature')
        if not self.trends.empty and feature_ids:
            f_labels = [kg.node(f)['label'] for f in feature_ids]
            f_vecs = self.embedder.encode(f_labels)
            t_texts = (self.trends['name'] + ': ' + self.trends['keywords'].fillna('')).tolist()
            t_vecs = self.embedder.encode(t_texts)
            sims = t_vecs @ f_vecs.T
            for i, t in enumerate(self.trends.itertuples()):
                tid = kg.add_node('trend:' + norm(t.name), 'Trend', t.name,
                                  volume=None if pd.isna(t.volume) else float(t.volume),
                                  impact=None if pd.isna(t.impact) else float(t.impact),
                                  date=None if pd.isna(t.date) else str(t.date.date()))
                for j in np.argsort(-sims[i])[:3]:
                    if sims[i, j] >= 0.3:
                        kg.add_edge(tid, feature_ids[j], 'AFFECTS', similarity=float(sims[i, j]))
                if not pd.isna(t.date):
                    per = kg.add_node('period:' + t.date.strftime('%Y-%m'), 'Period', t.date.strftime('%Y-%m'))
                    kg.add_edge(tid, per, 'IN_PERIOD')

        # Sales periods
        for s in self.sales.itertuples() if not self.sales.empty else []:
            kg.add_node('period:' + s.date.strftime('%Y-%m'), 'Period', s.date.strftime('%Y-%m'),
                        revenue=None if pd.isna(s.revenue) else float(s.revenue))

        # Semantically similar features (e.g. a competitor's catalogue feature vs a review topic)
        if len(feature_ids) > 1:
            labels = [kg.node(f)['label'] for f in feature_ids]
            vecs = self.embedder.encode(labels)
            sims = vecs @ vecs.T
            for i in range(len(feature_ids)):
                for j in range(i + 1, len(feature_ids)):
                    if sims[i, j] >= 0.55:
                        kg.add_edge(feature_ids[i], feature_ids[j], 'SIMILAR_TO', similarity=float(sims[i, j]))

        # Generic records: link to known entities whose names appear in the row
        name_index = {kg.node(n)['label'].lower(): n for n in kg.nodes_of_type('Brand') + kg.nodes_of_type('Product')
                      if len(kg.node(n)['label']) > 2}
        for e, df in self.generic_sets:
            for i, row in df.head(2000).iterrows():
                rid = f"record:{e['id']}:{i}"
                kg.add_node(rid, 'Record', ', '.join(f'{k}={v}' for k, v in list(row.items())[:3]), ds=e['id'])
                for v in row.values:
                    n = name_index.get(str(v).lower())
                    if n:
                        kg.add_edge(rid, n, 'RELATES_TO')
        self.graph = kg

    # ------------------------------------------------------------------
    # Vector index
    # ------------------------------------------------------------------
    def _build_vectors(self, progress):
        store = VectorStore(self.embedder.dim)
        rv = self.reviews
        if not rv.empty:
            vecs = self._review_vectors(progress)
            keep = (rv['full_text'].str.len() > 3).values
            docs = [{'kind': 'review', 'node': 'review:' + r.rid, 'text': _clip_text(r.full_text),
                     'meta': {'rating': None if pd.isna(r.rating) else float(r.rating),
                              'sentiment': round(float(r.sentiment), 2), 'feature': r.topic,
                              'customer': r.customer, 'brand': r.brand,
                              'date': None if pd.isna(r.date) else str(r.date.date())}}
                    for r, k in zip(rv.itertuples(), keep) if k]
            store.add(vecs[keep], docs)
        if not self.products.empty:
            pr = self.products
            texts = [' | '.join(str(x) for x in (p.title, p.brand, p.category, _clip_text(p.text, 300)) if x)
                     for p in pr.itertuples()]
            progress(f'Embedding {len(texts):,} products')
            vecs = self.embedder.encode_cached('products_' + '_'.join(sorted(pr['ds'].unique())), texts)
            docs = [{'kind': 'product', 'node': 'product:' + str(p.pid), 'text': t,
                     'meta': {'brand': p.brand, 'price': None if pd.isna(p.price) else float(p.price),
                              'rating': None if pd.isna(p.rating) else float(p.rating)}}
                    for p, t in zip(pr.itertuples(), texts)]
            store.add(vecs, docs)
        # Entity summary documents so queries can hit features / brands / trends directly
        ent_docs, ent_texts = [], []
        for ntype in ('Feature', 'Brand', 'Trend'):
            for n in self.graph.nodes_of_type(ntype):
                d = self.graph.node(n)
                ent_texts.append(f"{ntype}: {d['label']}")
                ent_docs.append({'kind': ntype.lower(), 'node': n, 'text': self.graph.describe(n), 'meta': {}})
        if ent_docs:
            progress(f'Embedding {len(ent_texts):,} feature / brand / trend summaries')
            store.add(self.embedder.encode_cached('entities', ent_texts), ent_docs)
        for e, df in self.generic_sets:
            sub = df.head(2000)
            texts = ['; '.join(f'{k}: {v}' for k, v in row.items() if pd.notna(v))[:500] for _, row in sub.iterrows()]
            vecs = self.embedder.encode_cached(f"{e['id']}_records", texts)
            store.add(vecs, [{'kind': 'record', 'node': f"record:{e['id']}:{i}", 'text': t, 'meta': {'dataset': e['name']}}
                             for i, t in zip(sub.index, texts)])
        self.store = store

    # ------------------------------------------------------------------
    # Helpers used by agents
    # ------------------------------------------------------------------
    def brands(self):
        names = set()
        if not self.products.empty:
            names.update(self.products['brand'].dropna().unique())
        if not self.reviews.empty:
            names.update(self.reviews['brand'].dropna().unique())
        return sorted(names, key=str.lower)

    def summary(self):
        return {
            'datasets': [{'name': e['name'], 'kind': e['kind'], 'rows': e['rows']} for e in self.datasets],
            'reviews': int(len(self.reviews)), 'products': int(len(self.products)),
            'sales_periods': int(len(self.sales)), 'trends': int(len(self.trends)),
            'customer_sets': len(self.customer_sets), 'features': int(len(self.topics)),
            'topic_source': self.topic_source, 'graph': self.graph.stats(),
            'vectors': len(self.store) if self.store else 0,
            'embedding_backend': self.embedder.backend if self.embedder else None,
            'built_at': self.built_at, 'notes': self.notes,
        }
