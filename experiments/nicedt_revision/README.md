# NICEDT-2027 Paper 377: evaluation scripts and results

Scripts and raw outputs behind the measurements in the revised paper *GraphRAG-Driven Multi-Agent Architecture for
Explainable Cognitive Product Intelligence and Decision Support*. They run on the unchanged application code of this
branch (`paper-nicedt-2027`); the scripts only import it.

## Data

The experiments use a 10,000-review / 10,000-product sample of the **All Beauty** category of
[Amazon Reviews'23](https://amazon-reviews-2023.github.io/) (Hou et al.). The dataset is not redistributed here:
download `All_Beauty.jsonl` and `meta_All_Beauty.jsonl` from the dataset page and register them in the app, which
writes its processed files to `data/` (git-ignored).

## Running

Python 3.11 with the packages listed in `results/00_versions.json`. Scripts that call Google Gemini need
`GEMINI_API_KEY` in a `.env` file in the project folder (never committed). From the project folder:

```powershell
$env:PYTHONIOENCODING = "utf-8"
python experiments\nicedt_revision\00_versions.py          # software versions, seed, hardware
python experiments\nicedt_revision\01_baseline.py          # knowledge base, sentiment and latency (Table 2)
python experiments\nicedt_revision\02_forecast_rolling.py  # forecasting, original hold-out and six rolling windows (Table 4)
python experiments\nicedt_revision\03_routing_schema.py    # agent routing and schema detection (Section 5.2)
python experiments\nicedt_revision\04_ablation_generate.py # vector-only / graph-only / hybrid answers (Table 3), uses Gemini
python experiments\nicedt_revision\05b_judge_batched.py    # LLM judge, one request per question, uses Gemini
python experiments\nicedt_revision\05_judge.py --summary-only --judge "gemini-3.5-flash (batched A/B/C)"
python experiments\nicedt_revision\06_path_validation.py --no-judge  # structural and data check of evidence paths
python experiments\nicedt_revision\07_figure2.py           # Fig. 2
python experiments\nicedt_revision\08a_paths_sheet.py      # 30-path sheet for the two-author check
python experiments\nicedt_revision\09_sensitivity.py       # retrieval parameter sensitivity
```

Seed 42 is used for all random steps. LLM answers vary between runs even at low temperature, so re-running `04`
and `05` gives similar but not identical numbers; the files in `results/` are the runs reported in the paper.

## Files

| File | Contents |
|---|---|
| `routing_questions.csv` | 50 labelled routing questions (eight per agent, ten needing several agents); drafted with AI assistance |
| `schema_ground_truth.json` | Expected dataset kind and column roles for the 11 test files |
| `results/04_generations.jsonl` | Every answer of the retrieval comparison with its exact prompt, sources, paths and timings (21 questions x 3 modes) |
| `results/05_judgements.jsonl` | Raw judge output (gemini-3.5-flash, temperature 0, modes shown blind in random order) |
| `results/05_ablation_summary.json`, `05_ablation_per_answer.csv` | Table 3 metrics. Question R4 could not be scored (the judge request repeatedly timed out), so the summary covers 20 questions |
| `results/06_paths.csv`, `06_paths.json` | All 95 evidence paths with structural and data checks; `in_sample` marks the 30-path random sample |
| `results/08_author_path_check.xlsx`, `08_paths_agreement.json` | Two authors' independent ratings of the 30 sampled paths, and their agreement (percent and Cohen's kappa) |
| `results/b1_original_example_chat_2026-10-13.json` | The example query of Section 5.5 (answer, sources and paths) |
| other `results/` files | Outputs of scripts 00-03, 07 and 09 |

The scripts were written with AI assistance (Anthropic Claude); see the Declaration of Generative AI Use in the paper.
