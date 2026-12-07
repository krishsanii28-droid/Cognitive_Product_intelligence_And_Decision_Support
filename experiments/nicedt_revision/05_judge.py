"""C1 scoring: LLM-as-judge for evidence precision and answer faithfulness.

Judge model: --judge (default gemini-3.5-flash, a larger model than the generator gemini-3.5-flash-lite), temperature 0,
JSON output. The judge is never told which retrieval mode produced a record.

  evidence precision  = relevant snippets / retrieved snippets (per answer; answers with no snippets reported apart)
  faithfulness        = claims supported by the generator's full prompt context / all factual claims in the answer
  citation precision  = cited claims whose cited [S#] snippets themselves support the claim / cited claims

Outputs: results/05_judgements.jsonl (raw judge output, resumable), results/05_ablation_summary.json,
         results/05_ablation_per_answer.csv, results/05_human_check_claims.csv (sample for authors to verify the judge)
"""
import argparse
import json
import os
import random
import re
import statistics
import time

import pandas as pd

from common import RESULTS, save_json

import config

ap = argparse.ArgumentParser()
ap.add_argument('--judge', default='gemini-3.5-flash')
ap.add_argument('--summary-only', action='store_true', help='only compute metrics from existing judgements')
args = ap.parse_args()

from google import genai  # noqa: E402
from google.genai import types  # noqa: E402

client = genai.Client(api_key=config.GEMINI_API_KEY)
GEN = os.path.join(RESULTS, '04_generations.jsonl')
OUT = os.path.join(RESULTS, '05_judgements.jsonl')

REL_SYS = ('You evaluate the retrieval step of an e-commerce analytics assistant. Be strict and consistent. '
           'Return only JSON.')
REL_TMPL = """QUESTION: {q}

Retrieved evidence snippets:
{snips}

For each snippet decide whether it contains information that is useful for answering the QUESTION
(it concerns the products, brands, features, customers or time period the question asks about). Generic
or off-topic snippets are not relevant.
Return JSON: {{"labels": [{{"ref": "S1", "relevant": 1}}, ...]}} with one entry per snippet, relevant = 1 or 0."""

FAITH_SYS = ('You check whether an AI answer is faithful to the context it was given. Be strict and consistent. '
             'Return only JSON.')
FAITH_TMPL = """CONTEXT GIVEN TO THE ASSISTANT (question, computed analysis and retrieved evidence):
<<<
{ctx}
>>>

ASSISTANT ANSWER:
<<<
{ans}
>>>

Task:
1. Split the ANSWER into atomic factual claims about the data (numbers, products, brands, features, sentiment,
   ratings, trends, forecasts, what the data does or does not contain). Do not include pure advice or
   recommendations, headings or generic statements.
2. For each claim give:
   - "supported": true if the claim is fully supported by the CONTEXT, otherwise false;
   - "citations": the snippet labels (e.g. "S3") attached to that claim in the answer, [] if none;
   - "citation_supported": if citations is non-empty, true if the text of the cited snippets in the CONTEXT
     (the lines starting with [S#]) supports the claim, otherwise false; null if there are no citations.
Return JSON: {{"claims": [{{"claim": "...", "supported": true, "citations": ["S1"], "citation_supported": true}}]}}"""


def call(system, user):
    cfg = types.GenerateContentConfig(system_instruction=system, temperature=0.0, response_mime_type='application/json')
    for attempt in range(5):
        try:
            r = client.models.generate_content(model=args.judge, contents=user, config=cfg)
            txt = r.text or ''
            txt = re.sub(r'^```(json)?|```$', '', txt.strip()).strip()
            return json.loads(txt)
        except Exception as e:  # rate limits / malformed JSON: back off and retry
            if 'PerDay' in str(e):
                raise SystemExit(f'Daily Gemini quota for {args.judge} is used up; re-run later (finished answers are kept).')
            print('judge retry', attempt + 1, type(e).__name__, str(e)[:200], flush=True)
            time.sleep(20 * (attempt + 1))
    return None


gens = [json.loads(l) for l in open(GEN, encoding='utf-8')]
gens = [g for g in gens if not g.get('error')]
gens = list({(g['qid'], g['mode']): g for g in gens}.values())  # last successful record per pair
done = {}
if os.path.exists(OUT):
    for l in open(OUT, encoding='utf-8'):
        j = json.loads(l)
        if j.get('relevance') is not None and j.get('faithfulness') is not None and j.get('judge') == args.judge:
            done[(j['qid'], j['mode'])] = j

for g in gens:
    key = (g['qid'], g['mode'])
    if key in done or args.summary_only:
        continue
    rel = None
    if g['sources']:
        snips = '\n'.join(f"[{s['ref']}] {s['text']}" for s in g['sources'])
        rel = call(REL_SYS, REL_TMPL.format(q=g['question'], snips=snips))
    else:
        rel = {'labels': []}
    faith = call(FAITH_SYS, FAITH_TMPL.format(ctx=g['prompt']['user'], ans=g['answer']))
    j = {'qid': g['qid'], 'mode': g['mode'], 'judge': args.judge, 'relevance': rel, 'faithfulness': faith}
    with open(OUT, 'a', encoding='utf-8') as f:
        f.write(json.dumps(j, ensure_ascii=False) + '\n')
    done[key] = j
    print('judged', key, flush=True)

rows, claim_rows = [], []
for g in gens:
    j = done.get((g['qid'], g['mode']))
    if not j or j['relevance'] is None or j['faithfulness'] is None:
        continue
    labels = [int(x.get('relevant', 0)) for x in j['relevance'].get('labels', [])][:len(g['sources'])]
    claims = j['faithfulness'].get('claims', [])
    cited = [c for c in claims if c.get('citations')]
    rows.append({'qid': g['qid'], 'mode': g['mode'], 'agents': '+'.join(g['agents']), 'snippets': len(g['sources']),
                 'relevant': sum(labels), 'precision': (sum(labels) / len(labels)) if labels else None,
                 'paths': len(g['paths']), 'retrieval_ms': g['retrieval_ms'], 'total_s': g['total_s'],
                 'claims': len(claims), 'supported': sum(1 for c in claims if c.get('supported')),
                 'faithfulness': (sum(1 for c in claims if c.get('supported')) / len(claims)) if claims else None,
                 'cited_claims': len(cited), 'cited_supported': sum(1 for c in cited if c.get('citation_supported'))})
    for c in claims:
        claim_rows.append({'qid': g['qid'], 'mode': g['mode'], **{k: c.get(k) for k in ('claim', 'supported', 'citations', 'citation_supported')}})
df = pd.DataFrame(rows).sort_values(['qid', 'mode'])
df.to_csv(os.path.join(RESULTS, '05_ablation_per_answer.csv'), index=False)

summary = {'judge_model': args.judge, 'generator_model': gens[0]['model'] if gens else None, 'modes': {}}
for mode, d in df.groupby('mode'):
    p = d.precision.dropna()
    f = d.faithfulness.dropna()
    summary['modes'][mode] = {
        'answers': int(len(d)),
        'answers_without_evidence': int((d.snippets == 0).sum()),
        'evidence_precision_mean': round(float(p.mean()), 3) if len(p) else None,
        'evidence_precision_sd': round(float(p.std(ddof=1)), 3) if len(p) > 1 else None,
        'relevant_snippets_per_answer': round(float(d.relevant.mean()), 2),
        'faithfulness_mean': round(float(f.mean()), 3) if len(f) else None,
        'faithfulness_sd': round(float(f.std(ddof=1)), 3) if len(f) > 1 else None,
        'claims_total': int(d.claims.sum()), 'claims_supported_pooled': round(float(d.supported.sum() / max(d.claims.sum(), 1)), 3),
        'citation_precision_pooled': round(float(d.cited_supported.sum() / max(d.cited_claims.sum(), 1)), 3),
        'cited_claims_total': int(d.cited_claims.sum()),
        'paths_per_answer': round(float(d.paths.mean()), 2),
        'retrieval_ms_mean': round(float(d.retrieval_ms.mean()), 1), 'retrieval_ms_max': round(float(d.retrieval_ms.max()), 1),
        'answer_s_mean': round(float(d.total_s.mean()), 1), 'answer_s_max': round(float(d.total_s.max()), 1),
    }
# paired comparison on questions answered in all modes
piv = df.pivot(index='qid', columns='mode', values='faithfulness').dropna()
pivp = df.pivot(index='qid', columns='mode', values='precision').dropna()
cmp = {}
for other in ('vector_only', 'graph_only'):
    if 'hybrid' in piv and other in piv:
        cmp[f'faithfulness_hybrid_vs_{other}'] = {'n': int(len(piv)), 'hybrid_higher': int((piv.hybrid > piv[other]).sum()),
                                                  'equal': int((piv.hybrid == piv[other]).sum()),
                                                  'lower': int((piv.hybrid < piv[other]).sum())}
    if 'hybrid' in pivp and other in pivp:
        cmp[f'precision_hybrid_vs_{other}'] = {'n': int(len(pivp)), 'hybrid_higher': int((pivp.hybrid > pivp[other]).sum()),
                                               'equal': int((pivp.hybrid == pivp[other]).sum()),
                                               'lower': int((pivp.hybrid < pivp[other]).sum())}
summary['paired'] = cmp
save_json('05_ablation_summary.json', summary)

random.seed(42)
cr = pd.DataFrame(claim_rows)
if len(cr):
    sample = cr.sample(min(60, len(cr)), random_state=42).sort_values(['qid', 'mode'])
    sample = sample.assign(author1_supported='', author2_supported='')
    sample.to_csv(os.path.join(RESULTS, '05_human_check_claims.csv'), index=False)
print(json.dumps(summary, indent=1))
