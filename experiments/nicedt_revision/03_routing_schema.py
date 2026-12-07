"""B2: expanded routing evaluation.  B3: schema-detection accuracy.  (No LLM calls, no KB build.)

Routing: questions and expected agents are in routing_questions.csv (authors should review the labels;
re-running this script recomputes everything). Scoring:
  - top1        : single-agent questions, the highest-scoring agent is the expected one
  - included    : the expected agent is among the routed agents (the criterion perf_check.py used)
  - fallback    : no keyword matched, so the coordinator sent the question to all five agents
  - multi_all   : multi-agent questions, every expected agent is routed
A fallback is never counted as correct.

Schema: ground-truth roles are in schema_ground_truth.json (written from the column names; authors should
check them). Each (file, role) pair is correct / wrong column / missed; extra roles are listed for review.

Outputs: results/03_routing.csv, results/03_routing.json, results/03_schema.csv, results/03_schema.json
"""
import json
import os
import tempfile

import pandas as pd

from common import HERE, RESULTS, ROOT, save_json

os.environ.setdefault('CPI_DATA_DIR', tempfile.mkdtemp(prefix='cpi_exp_'))  # never touch data/ for synthetic files
import ingest  # noqa: E402
from agents import AgentCoordinator  # noqa: E402

# ---------------- routing ----------------
qs = pd.read_csv(os.path.join(HERE, 'routing_questions.csv'))
DummyKB = type('KB', (), {'graph': None})
coord = AgentCoordinator(DummyKB(), None, lambda: {})
ALL = ['voice', 'competitor', 'trend', 'forecast', 'recommendation']
rows = []
for r in qs.itertuples():
    expected = r.expected.split('+')
    q = r.question.lower()
    from agents import ROUTING_KEYWORDS
    scores = {k: sum(1 for w in words if w in q) for k, words in ROUTING_KEYWORDS.items()}
    routed = coord.route(r.question)
    fallback = all(v == 0 for v in scores.values())
    rows.append({'id': r.id, 'type': r.type, 'question': r.question, 'expected': r.expected,
                 'routed': '+'.join(routed), 'scores': json.dumps(scores), 'fallback': fallback,
                 'top1': (not fallback) and routed[0] == expected[0] if r.type == 'single' else None,
                 'included': (not fallback) and expected[0] in routed if r.type == 'single' else None,
                 'multi_all': (not fallback) and set(expected) <= set(routed) if r.type == 'multi' else None})
df = pd.DataFrame(rows)
df.to_csv(os.path.join(RESULTS, '03_routing.csv'), index=False)
single, multi = df[df.type == 'single'], df[df.type == 'multi']
per_agent = {a: {'n': int(len(g)), 'top1': int(g.top1.sum()), 'included': int(g.included.sum())}
             for a, g in single.groupby(single.expected)}
summary = {
    'single_questions': int(len(single)), 'multi_questions': int(len(multi)),
    'single_top1': f'{int(single.top1.sum())}/{len(single)}',
    'single_included': f'{int(single.included.sum())}/{len(single)}',
    'multi_all_expected_routed': f'{int(multi.multi_all.sum())}/{len(multi)}',
    'fallback_to_all_agents': int(df.fallback.sum()),
    'mean_agents_routed': round(df.routed.str.split('+').str.len().mean(), 2),
    'per_agent_single': per_agent,
    'misroutes': df[(df.type == 'single') & ~df.included.astype(bool) | (df.type == 'multi') & ~df.multi_all.astype(bool)]
    [['id', 'question', 'expected', 'routed', 'fallback']].to_dict('records'),
    'top1_errors_included_elsewhere': single[~single.top1.astype(bool) & single.included.astype(bool)]
    [['id', 'question', 'expected', 'routed']].to_dict('records'),
}
save_json('03_routing.json', summary)

# ---------------- schema detection ----------------
gt = json.load(open(os.path.join(HERE, 'schema_ground_truth.json'), encoding='utf-8'))
detected = {}
# Amazon files: the roles actually detected when the app ingested them (data/registry.json, no user override)
for e in json.load(open(os.path.join(ROOT, 'data', 'registry.json'), encoding='utf-8')):
    if e['name'] in gt and not e.get('user_override'):
        detected[e['name']] = {'kind': e['kind'], 'roles': e['roles']}
# Synthetic files from test_app.make_datasets and the bundled sample_data files: run detection directly
import sys  # noqa: E402
sys.argv = sys.argv[:1]
import test_app  # noqa: E402  (importing only defines the fixtures; the test temp dirs are not used here)
tmp = tempfile.mkdtemp(prefix='cpi_synth_')
paths = test_app.make_datasets(tmp) + [os.path.join(ROOT, 'sample_data', f) for f in sorted(os.listdir(os.path.join(ROOT, 'sample_data')))]
for p in paths:
    name = os.path.basename(p) if 'sample_data' not in p else 'sample_data/' + os.path.basename(p)
    df_, _ = ingest.read_any(p)
    roles = ingest.infer_roles(df_)
    detected[name] = {'kind': ingest.infer_kind(df_, roles), 'roles': roles}

srows = []
for name, spec in gt.items():
    if name.startswith('_'):
        continue
    d = detected.get(name)
    if d is None:
        srows.append({'file': name, 'item': 'file', 'expected': '', 'detected': 'NOT FOUND', 'result': 'missing file'})
        continue
    srows.append({'file': name, 'item': 'kind', 'expected': spec['kind'], 'detected': d['kind'],
                  'result': 'correct' if d['kind'] == spec['kind'] else 'wrong'})
    for role, cols in spec['roles'].items():
        cols = cols if isinstance(cols, list) else [cols]
        got = d['roles'].get(role)
        srows.append({'file': name, 'item': f'role:{role}', 'expected': '|'.join(cols), 'detected': got or '',
                      'result': 'correct' if got in cols else ('missed' if got is None else 'wrong')})
    for role, col in d['roles'].items():
        if role not in spec['roles']:
            srows.append({'file': name, 'item': f'role:{role}', 'expected': '(none)', 'detected': col,
                          'result': 'extra (check)'})
sdf = pd.DataFrame(srows)
sdf.to_csv(os.path.join(RESULTS, '03_schema.csv'), index=False)
roles_only = sdf[sdf.item.str.startswith('role:') & (sdf.result != 'extra (check)')]
kinds = sdf[sdf.item == 'kind']
amazon = [n for n in gt if 'Beauty' in n]
save_json('03_schema.json', {
    'files': int(len(kinds)),
    'kind_correct': f"{int((kinds.result == 'correct').sum())}/{len(kinds)}",
    'roles_correct': f"{int((roles_only.result == 'correct').sum())}/{len(roles_only)}",
    'roles_correct_amazon': f"{int(((roles_only.result == 'correct') & roles_only.file.isin(amazon)).sum())}/{int(roles_only.file.isin(amazon).sum())}",
    'roles_correct_synthetic': f"{int(((roles_only.result == 'correct') & ~roles_only.file.isin(amazon)).sum())}/{int((~roles_only.file.isin(amazon)).sum())}",
    'errors': sdf[sdf.result.isin(['wrong', 'missed', 'missing file'])].to_dict('records'),
    'extra_roles_to_review': sdf[sdf.result == 'extra (check)'].to_dict('records'),
    'detected': detected,
})
print(open(os.path.join(RESULTS, '03_routing.json')).read()[:1500])
