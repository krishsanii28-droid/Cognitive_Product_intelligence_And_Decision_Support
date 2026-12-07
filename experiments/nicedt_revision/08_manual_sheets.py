"""Manual check by two authors, used to validate the LLM judge.

  python 08_manual_sheets.py make    -> results/manual_check.xlsx (two sheets, judge verdicts hidden)
  python 08_manual_sheets.py agree   -> reads the filled workbook, writes results/08_agreement.json

Sheet "paths": the same 30 randomly sampled reasoning paths the judge saw (06_paths.csv, in_sample).
  Each author answers VALID = Y if the evidence text is plausibly about the linked product (and feature, if any),
  otherwise N.
Sheet "claims": 30 randomly sampled answer claims that carry [S#] citations (from the judge output), with the
  text of the cited snippets. Each author answers SUPPORTED = Y if the cited snippet text supports the claim.
  The retrieval mode is not shown.

Agreement: percentage agreement and Cohen's kappa between the two authors, and between the authors' consensus
(rows where both agree) and the judge.
"""
import json
import os
import sys

import pandas as pd

from common import RESULTS, save_json

XLSX = os.path.join(RESULTS, 'manual_check.xlsx')
N_CLAIMS, N_SEED = 30, 42


def kappa(a, b):
    a, b = list(a), list(b)
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    labels = set(a) | set(b)
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labels)
    return round((po - pe) / (1 - pe), 3) if pe < 1 else None


def make():
    paths = pd.read_csv(os.path.join(RESULTS, '06_paths.csv'))
    p = paths[paths.in_sample][['path_id', 'question', 'path', 'evidence_text', 'product_title', 'feature']].copy()
    p['author1_VALID (Y/N)'] = ''
    p['author2_VALID (Y/N)'] = ''
    p['notes'] = ''

    gens = {(g['qid'], g['mode']): g for g in map(json.loads, open(os.path.join(RESULTS, '04_generations.jsonl'), encoding='utf-8'))}
    rows = []
    for j in map(json.loads, open(os.path.join(RESULTS, '05_judgements.jsonl'), encoding='utf-8')):
        g = gens[(j['qid'], j['mode'])]
        snip = {s['ref']: s['text'] for s in g['sources']}
        for k, c in enumerate(j['faithfulness'].get('claims', [])):
            cites = [x.strip('[] ') for x in (c.get('citations') or [])]
            if cites and all(x in snip for x in cites):
                rows.append({'qid': j['qid'], 'mode': j['mode'], 'k': k, 'question': g['question'], 'claim': c.get('claim'),
                             'cited': ', '.join(cites),
                             'cited_snippet_text': '\n\n'.join(f'[{x}] {snip[x]}' for x in cites),
                             'judge_citation_supported': c.get('citation_supported')})
    c = pd.DataFrame(rows).sample(min(N_CLAIMS, len(rows)), random_state=N_SEED).reset_index(drop=True)
    c.insert(0, 'claim_id', [f'C{i + 1:03d}' for i in range(len(c))])
    c[['claim_id', 'qid', 'mode', 'k', 'judge_citation_supported']].to_csv(os.path.join(RESULTS, '08_claims_key.csv'), index=False)
    c = c[['claim_id', 'question', 'claim', 'cited', 'cited_snippet_text']]
    c['author1_SUPPORTED (Y/N)'] = ''
    c['author2_SUPPORTED (Y/N)'] = ''
    c['notes'] = ''

    with pd.ExcelWriter(XLSX, engine='openpyxl') as xw:
        pd.DataFrame({'Instructions': [
            'Two authors fill this in independently (do not look at each other\'s answers). Use only Y or N.',
            'Sheet "paths": VALID = Y if the evidence text is plausibly about the linked product (and the feature, if one is shown). Otherwise N.',
            'Sheet "claims": SUPPORTED = Y if the cited snippet text supports the claim as written (numbers and facts). Otherwise N.',
            'Do not change the id columns. Save the file with the same name, then tell Claude to run: 08_manual_sheets.py agree',
        ]}).to_excel(xw, sheet_name='README', index=False)
        p.to_excel(xw, sheet_name='paths', index=False)
        c.to_excel(xw, sheet_name='claims', index=False)
        from openpyxl.styles import Alignment
        for name, widths in (('README', [140]), ('paths', [9, 35, 70, 70, 40, 20, 14, 14, 25]),
                             ('claims', [9, 35, 60, 8, 80, 16, 16, 25])):
            ws = xw.sheets[name]
            for i, w in enumerate(widths):
                ws.column_dimensions[chr(65 + i)].width = w
            for row in ws.iter_rows(min_row=2):
                for cell in row:
                    cell.alignment = Alignment(wrap_text=True, vertical='top')
    print('saved', XLSX)


def yn(s):
    return s.astype(str).str.strip().str.upper().str[:1].map({'Y': True, 'N': False})


def agree():
    out = {}
    paths = pd.read_excel(XLSX, sheet_name='paths')
    judge_p = pd.read_csv(os.path.join(RESULTS, '06_paths.csv')).set_index('path_id')
    claims = pd.read_excel(XLSX, sheet_name='claims')
    key = pd.read_csv(os.path.join(RESULTS, '08_claims_key.csv')).set_index('claim_id')
    for name, df, col, judge in (
            ('paths', paths, 'VALID', lambda d: d.path_id.map(
                lambda i: bool(judge_p.at[i, 'judge_product_consistent']) and judge_p.at[i, 'judge_feature_consistent'] is not False)),
            ('claims', claims, 'SUPPORTED', lambda d: d.claim_id.map(key['judge_citation_supported']).astype(bool))):
        a1, a2 = yn(df[f'author1_{col} (Y/N)']), yn(df[f'author2_{col} (Y/N)'])
        ok = a1.notna() & a2.notna()
        if not ok.any():
            out[name] = 'not filled in yet'
            continue
        a1, a2, d = a1[ok], a2[ok], df[ok]
        both = a1 == a2
        j = judge(d)
        out[name] = {
            'rows_rated': int(ok.sum()),
            'author1_yes_pct': round(a1.mean() * 100, 1), 'author2_yes_pct': round(a2.mean() * 100, 1),
            'inter_author_agreement_pct': round(both.mean() * 100, 1), 'inter_author_kappa': kappa(a1, a2),
            'consensus_rows': int(both.sum()), 'consensus_yes_pct': round(a1[both].mean() * 100, 1) if both.any() else None,
            'judge_vs_consensus_agreement_pct': round((j[both] == a1[both]).mean() * 100, 1) if both.any() else None,
            'judge_vs_consensus_kappa': kappa(j[both], a1[both]) if both.any() else None,
        }
    save_json('08_agreement.json', out)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    {'make': make, 'agree': agree}[sys.argv[1] if len(sys.argv) > 1 else 'make']()
