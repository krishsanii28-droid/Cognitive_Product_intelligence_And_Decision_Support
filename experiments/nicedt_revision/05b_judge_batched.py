"""C1 scoring on the free Gemini tier: one judge request per question (21 requests instead of 126).

The three answers to a question (vector_only, graph_only, hybrid) are shuffled with a fixed seed and shown as
A / B / C, so the judge is not told which retrieval mode produced which answer. The computed analysis is identical
across modes and is shown once; each answer is shown with its own retrieved GraphRAG context.
(Blinding is partial: a vector-only context has no entity facts or graph paths, which the judge can see.)

For every answer the judge returns
  - a relevance label (1/0) for each retrieved snippet          -> evidence precision
  - the answer's atomic factual claims, each marked supported / not supported by that answer's context,
    with the [S#] citations it carries and whether the cited snippets support it -> faithfulness, citation precision

Records are written to results/05_judgements.jsonl in the same per-(question, mode) format as 05_judge.py, then
the summary is computed with:  05_judge.py --summary-only --judge <model>
Waits automatically when the free daily quota is used up (see common.gemini_json).
"""
import argparse
import json
import os
import random
import subprocess
import sys

from common import HERE, RESULTS, gemini_json

ap = argparse.ArgumentParser()
ap.add_argument('--judge', default='gemini-3.5-flash')
args = ap.parse_args()
JUDGE_NAME = args.judge + ' (batched A/B/C)'

GEN = os.path.join(RESULTS, '04_generations.jsonl')
OUT = os.path.join(RESULTS, '05_judgements.jsonl')
SPLIT = '=== GRAPHRAG CONTEXT ==='

SYSTEM = ('You evaluate answers from an e-commerce analytics assistant against the context the assistant was given. '
          'Be strict and apply the same standard to every answer. Return only JSON.')
TASK = """For EACH answer (A, B, C):
1. For each of that answer's retrieved snippets [S#], decide whether it contains information useful for answering
   the QUESTION (it concerns the products, brands, features, customers or period asked about): relevant = 1 or 0.
2. Split the answer into atomic factual claims about the data (numbers, products, brands, features, sentiment,
   ratings, trends, forecasts, what the data does or does not contain). Exclude pure advice, headings and generic text.
   For each claim give:
   - "supported": true if fully supported by the SHARED ANALYSIS or by THAT answer's own GraphRAG context, else false;
   - "citations": the [S#] labels attached to the claim in the answer ([] if none);
   - "citation_supported": true/false whether the text of the cited snippets (in that answer's context) supports
     the claim; null if no citations.
Return JSON exactly in this form:
{"A": {"relevance": [{"ref": "S1", "relevant": 1}], "claims": [{"claim": "...", "supported": true, "citations": ["S1"], "citation_supported": true}]},
 "B": {...}, "C": {...}}"""

gens = [json.loads(l) for l in open(GEN, encoding='utf-8')]
gens = {(g['qid'], g['mode']): g for g in gens if not g.get('error')}
qids = list(dict.fromkeys(q for q, _ in gens))

done = set()
if os.path.exists(OUT):
    for l in open(OUT, encoding='utf-8'):
        j = json.loads(l)
        if j.get('judge') == JUDGE_NAME:
            done.add(j['qid'])

for qid in qids:
    if qid in done:
        continue
    modes = ['hybrid', 'vector_only', 'graph_only']
    random.Random(f'nicedt-{qid}').shuffle(modes)
    labels = dict(zip('ABC', modes))
    analysis = {m: gens[(qid, m)]['prompt']['user'].split(SPLIT)[0] for m in modes}
    assert len(set(analysis.values())) == 1, f'analysis differs between modes for {qid}'
    parts = [f"QUESTION: {gens[(qid, modes[0])]['question']}\n",
             'SHARED ANALYSIS (identical for all answers):\n<<<\n' + analysis[modes[0]].split('=== ANALYSIS (computed from the loaded datasets) ===')[-1].strip() + '\n>>>\n']
    for lab, m in labels.items():
        g = gens[(qid, m)]
        ctx = g['prompt']['user'].split(SPLIT)[1].strip()
        parts.append(f'===== ANSWER {lab} =====\nGRAPHRAG CONTEXT GIVEN WITH ANSWER {lab}:\n<<<\n{ctx}\n>>>\n'
                     f'ANSWER {lab}:\n<<<\n{g["answer"]}\n>>>\n')
    out = gemini_json(args.judge, SYSTEM, '\n'.join(parts) + '\n' + TASK)
    if not out or not all(k in out for k in 'ABC'):
        print(qid, 'judge returned no usable JSON; will retry on the next run', flush=True)
        continue
    with open(OUT, 'a', encoding='utf-8') as f:
        for lab, m in labels.items():
            o = out[lab] or {}
            f.write(json.dumps({'qid': qid, 'mode': m, 'blind_label': lab, 'judge': JUDGE_NAME,
                                'relevance': {'labels': o.get('relevance', [])},
                                'faithfulness': {'claims': o.get('claims', [])}}, ensure_ascii=False) + '\n')
    print(qid, 'judged', labels, flush=True)

remaining = [q for q in qids if q not in {json.loads(l)['qid'] for l in open(OUT, encoding='utf-8')
                                          if json.loads(l).get('judge') == JUDGE_NAME}]
if remaining:
    sys.exit(f'Not finished: {remaining}. Re-run this script.')
subprocess.run([sys.executable, os.path.join(HERE, '05_judge.py'), '--summary-only', '--judge', JUDGE_NAME], check=True)
