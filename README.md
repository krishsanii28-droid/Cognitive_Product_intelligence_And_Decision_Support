# Cognitive Product Intelligence & Decision Support Platform

A chat assistant for product managers. Five AI agents analyse whatever datasets you load. They use a knowledge
graph, semantic vector search (GraphRAG) and predictive models, and Google Gemini writes the answers.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
copy .env.example .env      # then put your GEMINI_API_KEY in .env
python app.py               # open http://localhost:5000
```

The first start downloads the embedding model (about 90 MB). Without a Gemini key, the app still works and replies
with each agent's analytical report instead of a conversational answer.

## Using it

1. Open **Data sources** and drop in any CSV, TSV, JSON, JSONL or Excel files. The app detects each column's meaning
   (review text, rating, date, customer, product, brand, price, revenue, churn…) and the dataset kind. If the
   detection is wrong, use **Edit mapping**.
2. Optionally pick **Our brand** in the top bar. Competitor comparisons and recommendations are then made relative
   to that brand.
3. Choose an agent from the dropdown under the message box (or **Auto** to let the agents collaborate) and ask.
   Each answer includes charts and a collapsible **Evidence & GraphRAG paths** panel.
   - **Traceable citations.** `[S1]`-style labels in the answer are clickable chips: hover shows the full snippet,
     its metadata and its own graph path (customer → review → *feature it mentions* → trend, review → product →
     brand, and the brand's sentiment on that feature); click jumps to the snippet in the panel. Agent tags such as
     `[Customer Voice]` show that agent's computed findings. After each answer a citation check flags any `[S#]` the
     model cited that retrieval never returned (struck through in red) and any agent tag for an agent that was not
     consulted. Paths from the entities linked to the question say which snippets support them.
   - **Question-specific charts** (`charts.py`). The charts follow the question's intent (time series for trend
     questions, the matching series for forecasts, brand comparisons for competitor questions, rating
     distributions, …) and its focus: brands and features named in it or linked by GraphRAG. Every value is computed
     from the loaded data; groups with fewer than 3 reviews are left out, and each chart's subtitle says what it is
     filtered to and how many records it rests on. Charts marked *overview* are an agent's unfiltered default.
   - **Review topics you can read** (`topic_names.py`). Reviews are grouped by meaning (KMeans on embeddings).
     Each group gets a plain-English name and a one-sentence description. Gemini writes them in one cached request
     when a key is set; otherwise each group is matched to the closest topic in a built-in list of everyday
     shopping topics. Sentiment is shown as **% positive / neutral / negative reviews** instead of a −1..1 score,
     and trends as **% of reviews earlier vs recently**. Click a topic bar in a chart, a Feature pill in an evidence
     path, or **Review topics explained** in the sidebar to see what a group is: its keywords, size, % positive and
     negative, average rating, top brands, typical reviews and what unhappy customers say. Every number in it is
     counted from the reviews.

Large files (for example the Amazon `All_Beauty` dumps) can be registered without uploading:

```powershell
python manage.py add "All_Beauty.jsonl 2" meta_All_Beauty.jsonl
python manage.py list
```

They are parsed on the next server start. Each file is sampled to `MAX_ROWS` rows, and rows that join with other
loaded datasets are kept first.

## Dataset kinds

| Kind | Detected when the file has… | Used by |
|---|---|---|
| reviews | free text (+ rating / customer / product / date) | Customer Voice, Trends, churn proxy |
| products | product or brand + price / rating / rating count / market share | Competitor Intelligence |
| sales | date + revenue / units / active customers / churn rate | Forecasting |
| customers | one row per customer with a churn label | Forecasting (churn model) |
| trends | trend / keyword + volume / impact / date | Market Trend |
| generic | anything else | GraphRAG retrieval and graph links |

## Architecture

| Component | Implementation |
|---|---|
| Ingestion & schema detection | `ingest.py`: format sniffing, reservoir sampling, column-role and dataset-kind inference |
| Sentiment | VADER on review text (a dataset's own sentiment column is used if present) |
| Product features | The dataset's feature/category column, or KMeans on embeddings with c-TF-IDF labels |
| Embeddings / vector DB | sentence-transformers `all-MiniLM-L6-v2` + FAISS (`vector_store.py`) |
| Knowledge graph | In-memory NetworkX graph: Customer, Review, Product, Brand, Feature, Trend, Period (`graph_store.py`) |
| GraphRAG | Vector retrieval + entity linking + 2-hop graph expansion + reasoning paths (`graphrag.py`) |
| Forecasting | Prophet and XGBoost, backtested on held-out months and combined with inverse-error weights (`forecasting.py`) |
| Churn | XGBoost classifier on a labelled customer file, or on a behavioural proxy built from review activity |
| Agents | Customer Voice, Competitor Intelligence, Market Trend, Forecasting, Recommendation + coordinator (`agents.py`) |
| LLM | Google Gemini with streamed answers (`llm.py`) |
| UI | Flask + server-sent events, ChatGPT-style chat (`templates/`, `static/`) |

Run the tests with `python -m unittest test_app -v`. The previous version of the code is kept in `legacy/`.
