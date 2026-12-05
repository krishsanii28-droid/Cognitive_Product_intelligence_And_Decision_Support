"""
Readable names for the review groups (topics) found by clustering.

Clustering labels each group with its three most distinctive words ("Price / Expected / Cute"),
which says little to a user. This module gives every group:
  - a short plain-English name and a one-sentence description,
  - its keywords, 3 typical reviews (closest to the group centre), size, % positive / negative,
    average rating and the brands it covers.

Naming uses Gemini when it is available (ONE request for all groups, cached on disk by the
groups' content, so rebuilding the same data costs nothing). Otherwise, or if the request fails,
each group is matched to the closest everyday topic in a fixed list by embedding similarity.
Every number shown with a group is computed from the reviews; only the name and the description
come from the model, and the UI says which source named each group.
"""
import hashlib
import json
import logging
import os
import re

import numpy as np

import config

log = logging.getLogger(__name__)

POS, NEG = 0.05, -0.05   # sentiment thresholds used everywhere in the app

# Everyday topics for the offline fallback: (name, text that describes it for the embedding)
TAXONOMY = [
    ('Scent & fragrance', 'smell scent fragrance perfume odour smells nice smells bad'),
    ('Price & value', 'price value for money worth it expensive cheap overpriced waste of money'),
    ('Packaging & delivery', 'packaging bottle box arrived shipping delivery leaking broken damaged seal'),
    ('Texture & feel', 'texture greasy sticky absorbs consistency thick thin feels on skin'),
    ('Skin results', 'skin face acne moisturiser dry skin irritation breakout glow'),
    ('Hair care', 'hair shampoo conditioner dryer straightener curls frizz styling'),
    ('Hair accessories & brushes', 'hair clips ties brush comb headband bristles'),
    ('Wigs & extensions', 'wig lace front hairline extensions synthetic hair'),
    ('Nails', 'nail polish gel manicure nails lasts chips'),
    ('Eyes & lashes', 'eyelashes lashes eyeliner mascara eye mask brows'),
    ('Makeup & colour', 'makeup colour shade lipstick foundation pigment blush'),
    ('Size & fit', 'size fit small large too big too small'),
    ('Quality & durability', 'quality broke stopped working durable lasted flimsy cheap material'),
    ('Ease of use', 'easy to use apply instructions simple convenient'),
    ('Looks & gifting', 'gift cute pretty beautiful looks lovely present'),
    ('Effectiveness', 'works effective results did not work no difference recommend'),
    ('Tools & devices', 'razor trimmer device battery charger electric tool'),
]


def _content_hash(groups):
    blob = json.dumps([[g['key'], g['reviews'], g['examples'][:3]] for g in groups], sort_keys=True)
    return hashlib.md5(blob.encode('utf-8', 'replace')).hexdigest()[:12]


def group_stats(rv, vecs, labels):
    """Per group: keywords, size, sentiment split, rating, brands and the most typical reviews."""
    groups = []
    for label in labels:
        mask = (rv['topic'] == label).values
        sub = rv[mask]
        if sub.empty:
            continue
        examples = []
        if vecs is not None and len(vecs) == len(rv):
            gv = vecs[mask]
            centre = gv.mean(axis=0)
            order = np.argsort(-(gv @ centre))
            # Typical = close to the group centre; prefer reviews that use the group's keywords and say
            # something (40+ characters), then fill up with the closest others
            kws = [t.strip().lower() for t in re.split(r'\s*/\s*', str(label)) if len(t.strip()) > 2]
            near = [' '.join(str(sub['full_text'].iloc[i]).split()) for i in order[:80]]
            rich = [t for t in near if len(t) >= 40 and any(re.search(r'\b' + re.escape(k), t.lower()) for k in kws)]
            seen = set()
            for t in rich + [t for t in near if len(t) >= 25]:
                if t[:60] not in seen:
                    seen.add(t[:60])
                    examples.append(t if len(t) <= 220 else t[:217] + '...')
                if len(examples) == 5:
                    break
        else:
            examples = [t[:220] for t in sub['full_text'].head(5)]
        # What unhappy customers say: the most negative reviews of the group that say something
        neg = sub[sub['sentiment'] < NEG].sort_values('sentiment')
        complaints = []
        for t in neg['full_text'].head(40):
            t = ' '.join(str(t).split())
            if len(t) >= 40 and all(t[:60] != c[:60] for c in complaints):
                complaints.append(t if len(t) <= 220 else t[:217] + '...')
            if len(complaints) == 2:
                break
        brands = sub['brand'].dropna().value_counts().head(3) if 'brand' in sub else []
        groups.append({
            'key': label,
            'terms': [t.strip() for t in re.split(r'\s*/\s*', str(label)) if t.strip() and t.strip() != '*'],
            'reviews': int(len(sub)),
            'share': round(float(mask.mean()), 4),
            'positive_share': round(float((sub['sentiment'] > POS).mean()), 4),
            'negative_share': round(float((sub['sentiment'] < NEG).mean()), 4),
            'avg_rating': None if sub['rating'].isna().all() else round(float(sub['rating'].mean()), 2),
            'top_brands': [{'brand': b, 'reviews': int(n)} for b, n in (brands.items() if len(brands) else [])],
            'examples': examples,
            'complaints': complaints,
        })
    return groups


def _gemini_names(llm, groups):
    lines = []
    for i, g in enumerate(groups):
        ex = '\n'.join(f'   - {e[:180]}' for e in g['examples'][:5])
        lines.append(f"Group {i}: keywords = {', '.join(g['terms'])}; {g['reviews']} reviews\n{ex}")
    system = ('You name groups of customer reviews for product managers. For each group, give a short plain-English '
              'name (2 to 5 words, no slashes, Title Case) that says what the customers in it are talking about, and '
              'one sentence (max 25 words) describing it. Base both only on the keywords and example reviews given. '
              'Names must all be different. Reply with JSON only: '
              '[{"group": 0, "name": "...", "description": "..."}, ...]')
    raw = llm.complete(system, '\n\n'.join(lines))
    raw = raw.strip().removeprefix('```json').removeprefix('```').removesuffix('```').strip()
    data = json.loads(raw)
    out = {}
    for item in data:
        i, name = int(item['group']), str(item.get('name', '')).strip()
        if 0 <= i < len(groups) and 2 <= len(name) <= 48 and '/' not in name:
            out[i] = (name, str(item.get('description', '')).strip()[:220])
    return out


def _unit(m):
    m = np.asarray(m, dtype='float32')
    return m / np.maximum(np.linalg.norm(m, axis=-1, keepdims=True), 1e-9)


def _taxonomy_names(embedder, groups, vecs_by_group):
    """Match each group to an everyday topic, using both what its reviews say (centre of the group)
    and its keywords (first keyword weighted most). Best matches are assigned first, one group per
    topic, so two groups only share a topic when nothing else fits."""
    names = [t[0] for t in TAXONOMY]
    tv = _unit(embedder.encode([t[1] for t in TAXONOMY]))
    scores = {}
    for i, g in enumerate(groups):
        terms = g['terms'][:3]
        kw = None
        if terms:
            w = np.array([1.0, 0.6, 0.4][:len(terms)], dtype='float32')
            kw = _unit((_unit(embedder.encode([t.lower() for t in terms])) * w[:, None]).sum(axis=0))
        c = vecs_by_group.get(i)
        parts = [tv @ _unit(v) for v in (c, kw) if v is not None]
        if parts:
            scores[i] = sum(parts) / len(parts)
    out, taken = {}, set()
    pairs = sorted(((float(sc[j]), i, j) for i, sc in scores.items() for j in range(len(names))), reverse=True)
    for sc, i, j in pairs:      # one topic per group, best fits first
        if i in out or j in taken or sc < 0.2:
            continue
        out[i] = (names[j], None)
        taken.add(j)
    for i, sc in scores.items():  # more groups than good topics: allow a shared topic if it fits well
        j = int(np.argmax(sc))
        if i not in out and sc[j] >= 0.35:
            out[i] = (names[j], None)
    return out


def name_topics(kb, llm=None, progress=lambda msg: None):
    """Return {old_label: info} with a unique readable `name` per group (see module docstring)."""
    rv = kb.reviews
    if rv.empty or 'topic' not in rv:
        return {}
    labels = list(kb.topics['label'])
    vecs = getattr(kb, '_rv_vecs', None)
    groups = group_stats(rv, vecs, labels)
    if kb.topic_source and 'column' in kb.topic_source:
        # Topics already come from a feature/category column in the data: those names are the user's own
        for g in groups:
            g.update(name=g['key'], description=None, name_source='dataset column')
        return {g['key']: g for g in groups}

    named, source = {}, None
    if llm is not None and getattr(llm, 'available', False):
        path = os.path.join(config.CACHE_DIR, f'topic_names_{_content_hash(groups)}.json')
        try:
            if os.path.exists(path):
                with open(path, encoding='utf-8') as f:
                    named = {int(k): tuple(v) for k, v in json.load(f).items()}
            else:
                progress('Naming review groups (one Gemini request)')
                named = _gemini_names(llm, groups)
                with open(path, 'w', encoding='utf-8') as f:
                    json.dump(named, f)
            source = f'Gemini ({llm.model})'
        except Exception as e:  # billing, quota, bad JSON: fall back quietly
            log.warning('Gemini topic naming failed, using the built-in topic list: %s', e)
            named = {}
    vecs_by_group = {}
    if vecs is not None and len(vecs) == len(rv):
        for i, g in enumerate(groups):
            vecs_by_group[i] = vecs[(rv['topic'] == g['key']).values].mean(axis=0)
    fallback = _taxonomy_names(kb.embedder, groups, vecs_by_group)

    used = set()
    for i, g in enumerate(groups):
        if i in named:
            name, desc, how = named[i][0], named[i][1], source
        elif i in fallback:
            name, desc, how = fallback[i][0], None, 'closest topic in the built-in list'
        else:
            name, desc, how = (', '.join(g['terms'][:3]).capitalize() or str(g['key'])), None, 'keywords'
        if name in used:   # two groups landed on the same everyday topic: tell them apart by keyword
            name = f"{name}: {g['terms'][0].lower()}" if g['terms'] else f'{name} ({i + 1})'
        while name in used:
            name += ' *'
        used.add(name)
        if not desc:
            desc = f"Reviews that often mention {', '.join(g['terms'][:3]).lower()}."
        g.update(name=name, description=desc, name_source=how)
    return {g['key']: g for g in groups}
