# NFL Knowledge Graph v2

A play-level knowledge graph of the 2019–2023 NFL regular seasons, built from four nflverse data sources and queried via Claude with the graph providing grounded context. Answers questions that flat tables can't easily handle — multi-hop, injury-correlated, lineup-aware — without the model hallucinating from training data.

For the graph design and the query architecture in detail, see [SCHEMA.md](SCHEMA.md).

---

## Quick start

```bash
# 1. set up environment
python -m venv venv
venv\Scripts\activate           # Windows PowerShell
# source venv/bin/activate       # macOS / Linux
pip install -r requirements.txt

# 2. add your Anthropic API key
#    create a .env file in the project root:
#    ANTHROPIC_API_KEY=sk-ant-...

# 3. one-time data + graph build (this takes a while)
python download_data.py        # ~5 GB of parquet, downloads to data/
python build_graph.py          # builds nfl_graph_v2.graphml (~5 min, ~400 MB)

# 4. choose an interface
python server.py               # chatbot UI at http://localhost:5001
# or
python query_graph.py          # interactive CLI
```

---

## Prerequisites

- **Python 3.10+**
- **Anthropic API key.** Get one at https://console.anthropic.com. Put it in a `.env` file at the project root:
  ```
  ANTHROPIC_API_KEY=sk-ant-...
  ```
- **~10 GB of free disk space.** The parquet data is ~5 GB; the resulting GraphML is ~400 MB.

---

## Setup

```bash
git clone <your-repo-url>
cd seis666_nfl_graph_v2

python -m venv venv
venv\Scripts\activate           # Windows
# source venv/bin/activate      # macOS / Linux

pip install -r requirements.txt
```

Create the `.env` file (it is gitignored):

```bash
echo ANTHROPIC_API_KEY=sk-ant-... > .env
```

---

## Building the graph

The graph is built in two steps. Both are one-time operations — you only repeat them if you want a fresh build.

### Step 1 — download the source data

```bash
python download_data.py
```

Fetches five parquet files per season (2019–2023) from the nflverse GitHub releases into `data/`:

| File | Source | Purpose |
|---|---|---|
| `pbp_{year}.parquet` | `load_pbp` | Per-play results |
| `injuries_{year}.parquet` | `load_injuries` | Weekly Out / Doubtful / Questionable designations |
| `participation_{year}.parquet` | `load_participation` | Offense/defense gsis_ids per play |
| `snap_counts_{year}.parquet` | `load_snap_counts` | Actual snap % per player per game |
| `rosters_{year}.parquet` | `load_rosters` | gsis_id → full name + position lookup |

Total download is ~5 GB. The script is resumable — already-downloaded files are skipped.

### Step 2 — build the graph

```bash
python build_graph.py
```

Joins all four sources via DuckDB, builds a NetworkX `MultiDiGraph` in memory, and writes `nfl_graph_v2.graphml`. Takes ~5 minutes on a modern laptop. Memory peaks around 200 MB thanks to columnar DuckDB queries.

When it finishes you should see something like:
```
GRAPH SUMMARY
Total nodes: ~170,000
Total edges: ~500,000+
```

---

## Using the graph

### Web chatbot (recommended)

```bash
python server.py
```

Opens a chatbot UI at `http://localhost:5001`. Messages render with markdown — bold, tables, lists. Three modes available from a toggle next to the input:

- **CKG** (default): one answer per question, grounded in the graph.
- **Side-by-side**: shows baseline (no graph) and CKG-Enhanced answers in the same bubble, so you can compare what the graph adds.
- **Baseline**: Claude alone, no graph context. For comparison.

Example questions:
- *Who led the Vikings in targets in 2023?*
- *Who led the NFL in interceptions in 2023?*
- *When Orlando Brown Jr. was out, what happened to Travis Kelce's targets?*
- *How did Davante Adams' production change after leaving Green Bay?*
- *Which receivers did Josh Allen throw to most in 2023?*

### CLI

```bash
python query_graph.py                              # interactive REPL
python query_graph.py "your question here"        # one-shot
python query_graph.py --compare "your question"   # before/after comparison
python query_graph.py --debug-context "your q"    # dump the context Claude sees
```

Interactive mode supports:
- `compare: <question>` — before/after comparison
- `entities: <question>` — show which players/teams the matcher resolved (without calling the API)

---

## Project structure

```
seis666_nfl_graph_v2/
├── download_data.py        Download nflverse parquet files
├── build_graph.py          Build the GraphML from the parquet files
├── query_graph.py          Query engine: entity matching + Claude API
├── server.py               Local web server (stdlib HTTP, no Flask)
├── web/
│   └── index.html          Chatbot UI (markdown rendering via marked.js)
├── diagnostic.py           Diagnostic checks against the graph and parquet
├── SCHEMA.md               Graph schema, edge types, query engine design
├── README.md               This file
├── requirements.txt
├── .env                    (gitignored) ANTHROPIC_API_KEY
├── .gitignore
├── data/                   (gitignored) Downloaded parquet files
├── venv/                   (gitignored) Python virtual environment
└── nfl_graph_v2.graphml    (gitignored) The built graph
```

---

## How it works (short version)

1. **Build phase** ([build_graph.py](build_graph.py)) joins five nflverse sources into a single `MultiDiGraph`. Every play is a node; players, games, teams, stadiums, and seasons are nodes too. Edges carry the relationship (`PASSER`, `RECEIVER`, `INTERCEPTED_BY`, `INJURY_DESIGNATION`, `SNAP_COUNT`, etc.). See [SCHEMA.md](SCHEMA.md) for the full node and edge catalog.

2. **Query phase** ([query_graph.py](query_graph.py)) parses your question to identify players/teams/seasons, walks the graph to extract relevant context, formats it into a structured data block, and asks Claude to answer **using only that block**. The system prompt explicitly forbids the model from naming players or citing numbers that don't appear verbatim in the data.

3. **Three answer paths** kick in depending on what the question mentions:
   - **Player(s)**: Pulls each player's per-season stats, top connections, injury history.
   - **Team**: Aggregates stats across every player who played for that team in the relevant seasons, then surfaces per-stat top-5 leaders (so Claude doesn't have to re-rank).
   - **League-wide stat question**: Walks every Play in the requested seasons and produces top-10 league leaders for the relevant stats.
   - **Two players on the same team**: Builds an injury-correlation slice (stats when player A was OUT vs PRESENT).

---

## Troubleshooting

**"Could not connect to server"** — `server.py` isn't running, or it's listening on a different port. Try `python server.py --port 5002` and open `http://localhost:5002`.

**"ANTHROPIC_API_KEY not set"** — Make sure `.env` exists at the project root and has `ANTHROPIC_API_KEY=sk-ant-...` on a single line. The server also accepts the key as an environment variable directly.

**Web UI shows raw markdown like `**bold**`** — The `marked.js` CDN didn't load (offline?). Refresh once you have internet, or replace the CDN reference in `web/index.html` with a local copy.

**An answer looks hallucinated** — Run the same question via `python query_graph.py --debug-context "..."` to see the exact data block Claude received. If a player isn't in that block but appears in the answer, the model is going beyond the data and we'd want to tighten the system prompt further. If the player IS in the block but the numbers look wrong, it's a build-side issue — run `python diagnostic.py` to inspect the graph against the raw parquet.

**Build fails partway through** — `build_graph.py` is not currently resumable; rerun from scratch. The download step IS resumable.

**The graph file is huge** — `nfl_graph_v2.graphml` is ~400 MB. It's listed in `.gitignore` and is rebuilt locally from the parquet, so it should never be committed to git.

---

## Dependencies

See [requirements.txt](requirements.txt). The main runtime deps are:

- `duckdb` — columnar SQL over the parquet files during build
- `networkx` — the graph itself
- `anthropic` — Claude API client
- `psutil` — memory checks during download

The web UI uses `marked.js` for markdown rendering, loaded from a CDN — no separate JS install needed.
