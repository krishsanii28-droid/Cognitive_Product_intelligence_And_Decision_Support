"""Paths-only manual check workbook (the 30 sampled paths of 06_paths.csv), so two authors can start before the
claims sheet exists. Same sample, same criterion and column names as 08_manual_sheets.py make; judge verdicts hidden.
Output: results/manual_check_paths.xlsx
"""
import os
import sys

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from common import RESULTS

out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RESULTS, 'manual_check_paths.xlsx')
paths = pd.read_csv(os.path.join(RESULTS, '06_paths.csv'))
p = paths[paths.in_sample][['path_id', 'question', 'path', 'evidence_text', 'product_title', 'feature']].copy()
p = p.fillna('')
p['author1_VALID (Y/N)'] = ''
p['author2_VALID (Y/N)'] = ''
p['notes'] = ''
assert len(p) == 30, len(p)

readme = [
    'Path check for NICEDT-2027 Paper 377 (Section 5.3; Reviewer 3, Comment 3.6).',
    '',
    'Each row is one evidence path the system returned with an answer: Customer -> WROTE -> Review -> ABOUT -> Product '
    '-> OFFERED_BY -> Brand. The 30 rows are a random sample (seed 42) of the 95 paths returned for 20 questions.',
    'The question is shown for context. "evidence_text" is the review (or product description) at the start of the path.',
    '',
    'For each row answer VALID:',
    '  Y = the evidence text is plausibly about the linked product (and about the feature, if a feature is shown).',
    '  N = it is about a different product or feature, or too vague to tell.',
    '',
    'Rules:',
    '  1. Two authors fill this in independently. Do not look at each other\'s answers or discuss rows until both are done.',
    '  2. Author 1 uses column G only, Author 2 column H only. Use only Y or N (there is a drop-down).',
    '  3. Use "notes" for anything unclear. Do not edit or re-order the other columns.',
    '  4. Save under the same file name and send it back; Claude then computes agreement between you and with the '
    'LLM judge (percent agreement and Cohen\'s kappa).',
    '',
    'Expected time: about 30-45 minutes per author.',
]

with pd.ExcelWriter(out, engine='openpyxl') as xw:
    pd.DataFrame({'Instructions': readme}).to_excel(xw, sheet_name='README', index=False)
    p.to_excel(xw, sheet_name='paths', index=False)
    ws = xw.sheets['README']
    ws.column_dimensions['A'].width = 140
    for row in ws.iter_rows():
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical='top')
    ws = xw.sheets['paths']
    for i, w in enumerate([9, 32, 60, 80, 38, 18, 13, 13, 25]):
        ws.column_dimensions[chr(65 + i)].width = w
    head_fill = PatternFill('solid', fgColor='D9E2F3')
    entry_fill = PatternFill('solid', fgColor='FFF2CC')
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = head_fill
        cell.alignment = Alignment(wrap_text=True, vertical='top')
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical='top')
        row[6].fill = entry_fill
        row[7].fill = entry_fill
    dv = DataValidation(type='list', formula1='"Y,N"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f'G2:H{len(p) + 1}')
    ws.freeze_panes = 'B2'
print('saved', out, len(p), 'rows')
