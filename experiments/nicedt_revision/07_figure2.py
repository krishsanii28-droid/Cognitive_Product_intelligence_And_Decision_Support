"""A2 / R1.3: redraw Fig. 2 with XGBoost added. Values are read from results/02_forecast_single_window.json
(the reproduced Table 3), so the figure always matches the table.
Outputs: results/fig2_forecast_mape.pdf and .png
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from common import RESULTS  # noqa: E402

d = json.load(open(os.path.join(RESULTS, '02_forecast_single_window.json'), encoding='utf-8'))
series = [('Review volume (demand proxy)', 'Review volume'), ('Average sentiment', 'Avg. sentiment')]
models = [('Linear', 'Linear trend', '#9e9e9e'), ('Prophet', 'Prophet', '#4c72b0'),
          ('XGBoost', 'XGBoost', '#dd8452'), ('Ensemble', 'Ensemble (proposed)', '#55a868')]
plt.rcParams.update({'font.size': 9, 'font.family': 'serif'})
fig, ax = plt.subplots(figsize=(4.8, 2.6))
x = np.arange(len(series))
w = 0.19
for i, (key, label, color) in enumerate(models):
    vals = [d[s]['MAPE_pct'][key] for s, _ in series]
    bars = ax.bar(x + (i - 1.5) * w, vals, w, label=label, color=color, edgecolor='black', linewidth=0.4)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1, f'{v:.1f}', ha='center', va='bottom', fontsize=7)
ax.set_xticks(x, [lab for _, lab in series])
ax.set_ylabel('MAPE (%)')
ax.set_ylim(0, max(max(d[s]['MAPE_pct'].values()) for s, _ in series) * 1.18)
ax.legend(ncol=4, fontsize=7, frameon=False, loc='upper center', bbox_to_anchor=(0.5, 1.17))
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout()
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(RESULTS, f'fig2_forecast_mape.{ext}'), dpi=300, bbox_inches='tight')
print('saved fig2')
