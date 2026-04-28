# NFL Knowledge Graph v2 — Schema Documentation

## Overview

This knowledge graph captures NFL play-by-play relationships at the **individual play level**, integrating four nflverse data sources into a unified graph that supports multi-hop traversal for relational questions that flat tables cannot answer without pre-planned JOINs.

**Architecture change from v1:** v1 aggregated statistics onto edges (e.g., "Mahomes threw to Kelce 780 times"). v2 creates a node for every play, enabling per-play analysis, lineup-aware queries, and injury correlation traversals.

**Data Scope:** Regular season only (`season_type == 'REG'`). Playoff games excluded. Deleted/nullified plays (`play_deleted == 1`) filtered out.

**Data Sources:**

| Source | What It Provides | Why It's Required |
|--------|-----------------|-------------------|
| `load_pbp()` | Plays — yards, down, distance, result, passer/receiver/rusher IDs | The outcome data — what actually happened |
| `load_injuries()` | Weekly designations: Out / Doubtful / Questionable / DNP | Injury context — maps absence to games |
| `load_participation()` | Who was on the field per play (offense + defense player IDs) | Per-play lineup confirmation |
| `load_snap_counts()` | Actual snap percentages per player per game | Ground truth — designation ≠ absence |
| `load_rosters()` | Player ID-to-name mapping (gsis_id → full name + position) | Entity resolution across sources |

**Graph Statistics (5 regular seasons, estimated):**
- ~165,000+ Play nodes
- ~2,000+ Player nodes
- ~1,400+ Game nodes
- 32 Team nodes, ~33 Stadium nodes, 5 Season nodes
- ~420,000+ edges total

---

## Entity Types (Nodes)

### Game
One node per regular-season game. Contains metadata linking to teams, stadium, and season.

| Attribute | Type | Description |
|-----------|------|-------------|
| `type` | string | Always `"Game"` |
| `season` | int | NFL season year (2019–2023) |
| `week` | int | Regular season week number |
| `home_team` | string | Home team abbreviation |
| `away_team` | string | Away team abbreviation |
| `stadium` | string | Venue name |
| `game_date` | string | Date of the game |

### Play
One node per offensive play (pass or run). This is the core entity — every relationship in the graph connects through plays.

| Attribute | Type | Description |
|-----------|------|-------------|
| `type` | string | Always `"Play"` |
| `play_type` | string | `"pass"` or `"run"` |
| `down` | int | Down (1–4) |
| `ydstogo` | int | Yards to go for first down |
| `yardline_100` | int | Yards from opponent's end zone |
| `yards_gained` | float | Yards gained on the play |
| `epa` | float | Expected Points Added |
| `wpa` | float | Win Probability Added |
| `posteam` | string | Possession team abbreviation |
| `defteam` | string | Defensive team abbreviation |
| `season` | int | Season year |
| `week` | int | Week number |
| `complete_pass` | int | 1 if completed, 0 otherwise |
| `pass_touchdown` | int | 1 if passing TD |
| `rush_touchdown` | int | 1 if rushing TD |
| `air_yards` | float | Distance ball traveled in the air |
| `yards_after_catch` | float | YAC |
| `pass_length` | string | `"short"` or `"deep"` |
| `pass_location` | string | `"left"`, `"middle"`, or `"right"` |
| `cp` | float | Completion probability (model-estimated) |
| `cpoe` | float | Completion probability over expected |
| `sack` | int | 1 if sack on this play |
| `interception` | int | 1 if interception on this play |
| `fumble` | int | 1 if fumble on this play |
| `penalty` | int | 1 if penalty on this play |
| `penalty_type` | string | Type of penalty if any |
| `desc` | string | Play description (truncated to 200 chars) |
| `offense_players` | string | Comma-separated gsis_ids on offense (from participation data) |
| `defense_players` | string | Comma-separated gsis_ids on defense (from participation data) |

### Player
One node per player who appeared in a pass or run play during 2019–2023 regular seasons.

| Attribute | Type | Description |
|-----------|------|-------------|
| `type` | string | Always `"Player"` |
| `name` | string | Full name (from roster lookup) |
| `gsis_id` | string | NFL GSIS player ID |
| `position` | string | Roster position (QB, WR, RB, DEF, etc.) |

### Team
One node per NFL franchise (32 total).

| Attribute | Type | Description |
|-----------|------|-------------|
| `type` | string | Always `"Team"` |
| `abbreviation` | string | Team abbreviation (KC, BUF, SF, etc.) |

### Stadium
One node per venue where games were played.

| Attribute | Type | Description |
|-----------|------|-------------|
| `type` | string | Always `"Stadium"` |
| `name` | string | Full stadium name |

### Season
One node per season year (2019–2023).

| Attribute | Type | Description |
|-----------|------|-------------|
| `type` | string | Always `"Season"` |
| `year` | int | Season year |

---

## Relationship Types (Edges)

### Game Structure

| Relationship | From → To | Description |
|-------------|-----------|-------------|
| **HAS_PLAY** | Game → Play | This game contains this play |
| **HOME_TEAM** | Game → Team | Home team for this game |
| **AWAY_TEAM** | Game → Team | Away team for this game |
| **PLAYED_AT** | Game → Stadium | Game was played at this venue |
| **IN_SEASON** | Game → Season | Game belongs to this season |

### Play-Level Connections

| Relationship | From → To | Attributes | Description |
|-------------|-----------|------------|-------------|
| **PASSER** | Play → Player | `passing_yards` | QB who threw the pass on this play |
| **RECEIVER** | Play → Player | `complete`, `air_yards`, `yac` | Intended receiver on this play |
| **RUSHER** | Play → Player | `rushing_yards` | Ball carrier on this play |
| **SACKED_BY** | Play → Player | — | Defender who recorded the sack |
| **INTERCEPTED_BY** | Play → Player | — | Defender who intercepted the pass |
| **FORCED_FUMBLE_BY** | Play → Player | — | Defender who forced the fumble |
| **QB_HIT_BY** | Play → Player | — | Defender who hit the QB |
| **PASS_DEFENDED_BY** | Play → Player | — | Defender who broke up the pass |

### Player Connections

| Relationship | From → To | Attributes | Description |
|-------------|-----------|------------|-------------|
| **PLAYED_FOR** | Player → Team | `seasons` | Player appeared in plays for this team |
| **INJURY_DESIGNATION** | Player → Game | `report_status`, `practice_status`, `season`, `week` | Injury report entry for this player/game |
| **SNAP_COUNT** | Player → Game | `offense_pct`, `defense_pct`, `offense_snaps`, etc. | Actual snap participation for this game |

---

## Multi-Hop Traversal Examples

### Example 1: "When Orlando Brown Jr. was out, what happened to Kelce's targets?"

```
(Player: Orlando Brown Jr.) -[INJURY_DESIGNATION: report_status="Out"]-> (Game: KC vs LV Wk8)
                                                                              |
(Game: KC vs LV Wk8) -[HAS_PLAY]-> (Play: #4721, #4731, #4756, ...)
                                         |
(Play: #4721) -[RECEIVER]-> (Player: Travis Kelce)

→ Aggregate Kelce's targets/receptions/yards in Brown-OUT games vs Brown-PRESENT games
→ Compare: reception rate, air yards, pass depth distribution, EPA
```

### Example 2: "Which defenders gave Mahomes the most trouble in 2022?"

```
(Player: Patrick Mahomes) <-[PASSER]- (Play: season=2022, sack=1)
                                           |
(Play) -[SACKED_BY]-> (Player: Defender X)

→ Also traverse: INTERCEPTED_BY, QB_HIT_BY edges from Mahomes' plays
→ Aggregate by defender: sacks + interceptions + QB hits = pressure score
```

### Example 3: "Was a specific player on the field for a play?"

```
(Play: #4721) → Check offense_players attribute → Contains gsis_id?
→ Yes: Player was on the field for this play
→ No: Player was not on the field

→ No need for a separate PARTICIPATED_IN edge — stored as node attribute
```

---

## Data Pipeline

```
nflverse parquet files (downloaded by download_data.py)
    │
    ├── pbp_{year}.parquet          → DuckDB SQL query (40 of 372 cols)
    ├── injuries_{year}.parquet     → DuckDB SQL query
    ├── participation_{year}.parquet → DuckDB SQL query
    ├── snap_counts_{year}.parquet  → DuckDB SQL query
    └── rosters_{year}.parquet      → DuckDB SQL query (ID→name mapping)
    │
    ▼
NetworkX DiGraph (in-memory construction)
    │
    ▼
nfl_graph_v2.graphml (persistent storage)
    │
    ▼
query_graph.py → Entity matching → Subgraph extraction → Claude API
```

**Memory optimization:** DuckDB queries parquet files columnar — only the ~40 needed columns are materialized, not all 372. This reduces memory from ~2GB+ to ~200MB during the build phase.

---

## Graph Rules and Constraints

1. **Regular season only** — `season_type == 'REG'`. Playoff games excluded.
2. **Deleted plays excluded** — `play_deleted == 1` filtered out before processing.
3. **Offensive plays only** — Only `pass` and `run` play types. Special teams excluded.
4. **Play-level granularity** — Each play is a node, not aggregated into edge counts.
5. **Participation as attributes** — Offense/defense player IDs stored as Play node attributes (comma-separated) to avoid millions of edges.
6. **GSIS-ID-based identity** — Players identified by `gsis_id` from roster data, resolved to full names via roster lookup. More reliable than name-based matching.
7. **Injury designation ≠ absence** — A "Questionable" designation doesn't mean the player was out. Snap count data provides ground truth.
8. **Directed edges** — All relationships have a defined direction.

---

## Known Limitations

- **Participation data starts 2016** — Available for all seasons in scope (2019–2023), but older data would be limited.
- **Snap count matching by name** — snap_counts use PFR player IDs while the graph uses GSIS IDs. Matching falls back to full name comparison, which may miss some players.
- **Single penalty per play** — Only the first penalty on multi-penalty plays is recorded.
- **Participation column format may vary** — The offense_players/defense_players format differs across nflverse releases. The builder adapts to available column names.
- **Play descriptions truncated** — `desc` field capped at 200 characters to manage graph size.
- **No drive-level nodes** — Drives are not modeled as separate entities. Play-to-game is direct.

---

## Comparison: v1 vs v2

| Aspect | v1 (Aggregated) | v2 (Play-Level) |
|--------|-----------------|-----------------|
| Play representation | Stats on edges | Individual Play nodes |
| Data sources | 1 (PBP only) | 4 (PBP + Injuries + Participation + Snap Counts) |
| Node count | ~2,200 | ~170,000 |
| Edge count | ~16,000 | ~420,000 |
| Query type | "How many times did X throw to Y?" | "When X was injured, what happened to Y's targets?" |
| Lineup data | None | Per-play offense/defense player IDs |
| Injury context | None | Weekly designations + snap % ground truth |
| Data loading | Pandas (all 372 cols) | DuckDB SQL (40 cols, columnar) |
| Memory during build | ~2GB+ | ~200MB (DuckDB columnar) |
