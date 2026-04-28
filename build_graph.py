"""
build_graph.py — Build the NFL Contextual Knowledge Graph (v2).

Architecture:
  Play-level nodes linked to Players, Games, Teams, Seasons, and Stadiums.
  Four nflverse data sources are joined via DuckDB SQL to produce a unified
  knowledge graph that supports multi-hop traversal for injury-correlation
  and lineup-impact questions.

Data Sources (local parquet, downloaded by download_data.py):
  1. pbp          — play-by-play: the plays themselves
  2. injuries     — weekly injury designations (Q/D/Out/DNP)
  3. participation — who was on the field per play (offense + defense IDs)
  4. snap_counts  — actual snap percentages per player per game
  5. rosters      — player ID-to-name mapping

Usage:
  python build_graph.py

Output:
  nfl_graph_v2.graphml
"""

import os
import gc
import time
import duckdb
import networkx as nx

# ── Configuration ────────────────────────────────────────────────────────────
SEASONS = list(range(2019, 2024))
DATA_DIR = "data"
OUTPUT_FILE = "nfl_graph_v2.graphml"

# Columns to pull from PBP (out of 372 available)
PBP_COLS = """
    season, season_type, week, game_id, play_id, play_type, play_deleted,
    posteam, defteam, home_team, away_team,
    down, ydstogo, yardline_100, yards_gained,
    "desc",
    passer_player_id, passer_player_name,
    receiver_player_id, receiver_player_name,
    rusher_player_id, rusher_player_name,
    sack, sack_player_id, sack_player_name,
    half_sack_1_player_id, half_sack_1_player_name,
    half_sack_2_player_id, half_sack_2_player_name,
    interception, interception_player_id, interception_player_name,
    fumble, fumble_lost, forced_fumble_player_1_player_id,
    forced_fumble_player_1_player_name,
    qb_hit, qb_hit_1_player_id, qb_hit_1_player_name,
    pass_defense_1_player_id, pass_defense_1_player_name,
    complete_pass, incomplete_pass, pass_touchdown, rush_touchdown,
    passing_yards, rushing_yards, air_yards, yards_after_catch,
    pass_length, pass_location,
    epa, cp, cpoe, wpa,
    penalty, penalty_team, penalty_type, penalty_yards,
    stadium, game_date, start_time
"""


def file_for(source, year):
    """Return the parquet file path for a given source and year."""
    return os.path.join(DATA_DIR, f"{source}_{year}.parquet")


def check_data_files():
    """Verify that required parquet files exist. Return list of available seasons."""
    available = []
    missing = []
    for year in SEASONS:
        pbp = file_for("pbp", year)
        if os.path.exists(pbp):
            available.append(year)
        else:
            missing.append(year)

    if missing:
        print(f"WARNING: Missing PBP data for seasons: {missing}")
        print("Run download_data.py first to fetch data.\n")

    if not available:
        print("ERROR: No PBP data files found. Cannot build graph.")
        raise SystemExit(1)

    # Check supplemental sources (non-fatal if missing)
    for source in ["injuries", "participation", "snap_counts", "rosters"]:
        found = [y for y in available if os.path.exists(file_for(source, y))]
        status = f"{len(found)}/{len(available)}"
        print(f"  {source:<16} {status} seasons available")

    return available


def load_roster_lookup(con, seasons):
    """Build a player ID -> full name lookup from roster files.

    Also tracks per-season team assignments so we can build accurate
    PLAYED_FOR edges for players who change teams (trades, free agency).
    """
    print("\n── Building roster lookup (ID → name) ──")
    lookup = {}
    for year in seasons:
        path = file_for("rosters", year)
        if not os.path.exists(path):
            continue
        try:
            rows = con.execute(f"""
                SELECT DISTINCT gsis_id, full_name, position, team
                FROM '{path}'
                WHERE gsis_id IS NOT NULL
                  AND full_name IS NOT NULL
            """).fetchall()
            for gsis_id, full_name, pos, team in rows:
                if gsis_id not in lookup:
                    lookup[gsis_id] = {
                        "full_name": full_name,
                        "position": pos or "UNK",
                        "team": team or "UNK",
                        "team_seasons": {},  # year -> team_abbr
                    }
                # Track this season's team (player may have multiple teams per season
                # from trades — last one wins, which is usually the regular season team)
                if team:
                    lookup[gsis_id]["team_seasons"][year] = team
        except Exception as e:
            print(f"  Roster {year}: {e}")

    print(f"  {len(lookup):,} unique player IDs mapped to names")
    return lookup


def resolve_name(roster_lookup, player_id, fallback_name):
    """Resolve a player ID to a display name using the roster lookup."""
    if player_id and player_id in roster_lookup:
        return roster_lookup[player_id]["full_name"]
    if fallback_name:
        return fallback_name
    return None


def build_game_nodes(con, G, seasons):
    """Create Game nodes from PBP data. One node per unique game_id."""
    print("\n── Building Game nodes ──")
    total = 0
    for year in seasons:
        path = file_for("pbp", year)
        games = con.execute(f"""
            SELECT DISTINCT
                game_id, season, week, home_team, away_team,
                stadium, game_date
            FROM '{path}'
            WHERE season_type = 'REG'
              AND (play_deleted IS NULL OR play_deleted != 1)
              AND game_id IS NOT NULL
        """).fetchall()

        for game_id, season, week, home, away, stadium, game_date in games:
            if game_id not in G:
                G.add_node(game_id, **{
                    "type": "Game",
                    "season": int(season) if season else 0,
                    "week": int(week) if week else 0,
                    "home_team": home or "",
                    "away_team": away or "",
                    "stadium": stadium or "",
                    "game_date": str(game_date) if game_date else "",
                })
                total += 1

    print(f"  {total:,} Game nodes created")
    return total


def build_team_and_season_nodes(G):
    """Create Team and Season nodes, plus edges linking Games to them."""
    print("\n── Building Team / Season / Stadium nodes + edges ──")
    teams = set()
    stadiums = set()
    season_set = set()

    for node, data in list(G.nodes(data=True)):
        if data.get("type") != "Game":
            continue
        home = data.get("home_team", "")
        away = data.get("away_team", "")
        stad = data.get("stadium", "")
        szn = data.get("season", 0)

        # Team nodes
        for t in [home, away]:
            if t:
                teams.add(t)
                tid = f"TEAM:{t}"
                if tid not in G:
                    G.add_node(tid, type="Team", abbreviation=t)
                # Edges
                if t == home:
                    G.add_edge(node, tid, relation="HOME_TEAM")
                else:
                    G.add_edge(node, tid, relation="AWAY_TEAM")

        # Stadium nodes
        if stad:
            sid = f"STADIUM:{stad}"
            if sid not in G:
                G.add_node(sid, type="Stadium", name=stad)
                stadiums.add(stad)
            G.add_edge(node, sid, relation="PLAYED_AT")

        # Season nodes
        if szn:
            szn_id = f"SEASON:{szn}"
            if szn_id not in G:
                G.add_node(szn_id, type="Season", year=szn)
                season_set.add(szn)
            G.add_edge(node, szn_id, relation="IN_SEASON")

    print(f"  {len(teams)} Team nodes, {len(stadiums)} Stadium nodes, {len(season_set)} Season nodes")


def build_play_nodes_and_player_edges(con, G, seasons, roster_lookup):
    """Create Play nodes and Player nodes, plus all play-level edges.

    This is the main workhorse — processes each season's PBP data via DuckDB,
    creates ~30K Play nodes per season, and links them to Players via
    PASSER, RECEIVER, RUSHER, SACKED_BY, INTERCEPTED_BY, etc. edges.
    """
    print("\n── Building Play nodes + Player edges ──")
    play_count = 0
    player_set = set()

    for year in seasons:
        path = file_for("pbp", year)
        t0 = time.time()

        rows = con.execute(f"""
            SELECT
                {PBP_COLS}
            FROM '{path}'
            WHERE season_type = 'REG'
              AND (play_deleted IS NULL OR play_deleted != 1)
              AND play_type IN ('pass', 'run')
              AND game_id IS NOT NULL
              AND play_id IS NOT NULL
            ORDER BY game_id, play_id
        """).fetchall()

        col_names = [desc[0] for desc in con.description]

        for row in rows:
            r = dict(zip(col_names, row))
            game_id = r["game_id"]
            play_id = int(r["play_id"]) if r["play_id"] else 0
            node_id = f"{game_id}_{play_id}"

            # ── Play node ──
            G.add_node(node_id, **{
                "type": "Play",
                "play_type": r["play_type"] or "",
                "down": int(r["down"]) if r["down"] else 0,
                "ydstogo": int(r["ydstogo"]) if r["ydstogo"] else 0,
                "yardline_100": int(r["yardline_100"]) if r["yardline_100"] else 0,
                "yards_gained": float(r["yards_gained"]) if r["yards_gained"] else 0.0,
                "epa": round(float(r["epa"]), 3) if r["epa"] else 0.0,
                "wpa": round(float(r["wpa"]), 4) if r["wpa"] else 0.0,
                "posteam": r["posteam"] or "",
                "defteam": r["defteam"] or "",
                "season": int(r["season"]) if r["season"] else year,
                "week": int(r["week"]) if r["week"] else 0,
                "complete_pass": int(r["complete_pass"] or 0),
                "pass_touchdown": int(r["pass_touchdown"] or 0),
                "rush_touchdown": int(r["rush_touchdown"] or 0),
                "air_yards": round(float(r["air_yards"]), 1) if r["air_yards"] else 0.0,
                "yards_after_catch": round(float(r["yards_after_catch"]), 1) if r["yards_after_catch"] else 0.0,
                "pass_length": r["pass_length"] or "",
                "pass_location": r["pass_location"] or "",
                "cp": round(float(r["cp"]), 4) if r["cp"] else 0.0,
                "cpoe": round(float(r["cpoe"]), 4) if r["cpoe"] else 0.0,
                "sack": int(r["sack"] or 0),
                "interception": int(r["interception"] or 0),
                "fumble": int(r["fumble"] or 0),
                "fumble_lost": int(r["fumble_lost"] or 0),
                "penalty": int(r["penalty"] or 0),
                "penalty_team": r["penalty_team"] or "",
                "penalty_type": r["penalty_type"] or "",
                "desc": (r["desc"] or "")[:200],  # truncate long descriptions
            })
            play_count += 1

            # ── HAS_PLAY edge (Game → Play) ──
            if game_id in G:
                G.add_edge(game_id, node_id, relation="HAS_PLAY")

            # ── Helper to add a player node + return its node ID ──
            def add_player(pid, pname, role):
                name = resolve_name(roster_lookup, pid, pname)
                if not name:
                    return None
                # Use ID-based node if available, else name-based
                p_node = f"PLAYER:{pid}" if pid else f"PLAYER:{name}"
                if p_node not in G:
                    pos = roster_lookup.get(pid, {}).get("position", role)
                    G.add_node(p_node, **{
                        "type": "Player",
                        "name": name,
                        "gsis_id": pid or "",
                        "position": pos or role,
                    })
                player_set.add(p_node)
                return p_node

            # ── Passer ──
            if r["passer_player_id"] or r["passer_player_name"]:
                p = add_player(r["passer_player_id"], r["passer_player_name"], "QB")
                if p:
                    G.add_edge(node_id, p, relation="PASSER",
                               passing_yards=float(r["passing_yards"] or 0))

            # ── Receiver ──
            if r["receiver_player_id"] or r["receiver_player_name"]:
                p = add_player(r["receiver_player_id"], r["receiver_player_name"], "WR")
                if p:
                    G.add_edge(node_id, p, relation="RECEIVER",
                               complete=int(r["complete_pass"] or 0),
                               air_yards=float(r["air_yards"] or 0),
                               yac=float(r["yards_after_catch"] or 0))

            # ── Rusher ──
            if r["rusher_player_id"] or r["rusher_player_name"]:
                p = add_player(r["rusher_player_id"], r["rusher_player_name"], "RB")
                if p:
                    G.add_edge(node_id, p, relation="RUSHER",
                               rushing_yards=float(r["rushing_yards"] or 0))

            # ── Sack ──
            is_sack = (r["sack"] is not None and float(r["sack"]) == 1)
            if is_sack:
                # Try main sack player first
                if r["sack_player_id"] or r["sack_player_name"]:
                    p = add_player(r["sack_player_id"], r["sack_player_name"], "DEF")
                    if p:
                        G.add_edge(node_id, p, relation="SACKED_BY")
                # Also capture half-sack players
                if r.get("half_sack_1_player_id") or r.get("half_sack_1_player_name"):
                    p = add_player(r["half_sack_1_player_id"], r["half_sack_1_player_name"], "DEF")
                    if p:
                        G.add_edge(node_id, p, relation="SACKED_BY")
                if r.get("half_sack_2_player_id") or r.get("half_sack_2_player_name"):
                    p = add_player(r["half_sack_2_player_id"], r["half_sack_2_player_name"], "DEF")
                    if p:
                        G.add_edge(node_id, p, relation="SACKED_BY")

            # ── Interception ──
            is_int = (r["interception"] is not None and float(r["interception"]) == 1)
            if is_int and (r["interception_player_id"] or r["interception_player_name"]):
                p = add_player(r["interception_player_id"], r["interception_player_name"], "DEF")
                if p:
                    G.add_edge(node_id, p, relation="INTERCEPTED_BY")

            # ── Forced fumble ──
            if r["forced_fumble_player_1_player_id"] or r["forced_fumble_player_1_player_name"]:
                p = add_player(r["forced_fumble_player_1_player_id"],
                               r["forced_fumble_player_1_player_name"], "DEF")
                if p:
                    G.add_edge(node_id, p, relation="FORCED_FUMBLE_BY")

            # ── QB hit ──
            is_qb_hit = (r["qb_hit"] is not None and float(r["qb_hit"]) == 1)
            if is_qb_hit and (r["qb_hit_1_player_id"] or r["qb_hit_1_player_name"]):
                p = add_player(r["qb_hit_1_player_id"], r["qb_hit_1_player_name"], "DEF")
                if p:
                    G.add_edge(node_id, p, relation="QB_HIT_BY")

            # ── Pass defended ──
            if r["pass_defense_1_player_id"] or r["pass_defense_1_player_name"]:
                p = add_player(r["pass_defense_1_player_id"],
                               r["pass_defense_1_player_name"], "DEF")
                if p:
                    G.add_edge(node_id, p, relation="PASS_DEFENDED_BY")

        elapsed = time.time() - t0
        print(f"  {year}: {len(rows):,} plays processed ({elapsed:.1f}s)")
        del rows
        gc.collect()

    print(f"  TOTAL: {play_count:,} Play nodes, {len(player_set):,} unique Players")
    return play_count


def add_player_team_edges(G):
    """Add PLAYED_FOR edges by looking at which team each player's plays belong to."""
    print("\n── Building PLAYED_FOR edges ──")
    player_teams = {}  # player_node -> set of (team_node, season)

    for node, data in G.nodes(data=True):
        if data.get("type") != "Play":
            continue
        posteam = data.get("posteam", "")
        defteam = data.get("defteam", "")
        season = data.get("season", 0)

        # Check successors (Play → Player edges)
        for _, target, edata in G.out_edges(node, data=True):
            rel = edata.get("relation", "")
            tdata = G.nodes.get(target, {})
            if tdata.get("type") != "Player":
                continue

            if rel in ("PASSER", "RECEIVER", "RUSHER"):
                team = posteam
            elif rel in ("SACKED_BY", "INTERCEPTED_BY", "FORCED_FUMBLE_BY",
                         "QB_HIT_BY", "PASS_DEFENDED_BY"):
                team = defteam
            else:
                continue

            if team:
                if target not in player_teams:
                    player_teams[target] = set()
                player_teams[target].add((f"TEAM:{team}", season))

    edge_count = 0
    for player_node, team_seasons in player_teams.items():
        # Group by team
        teams = {}
        for team_node, season in team_seasons:
            if team_node not in teams:
                teams[team_node] = []
            teams[team_node].append(season)

        for team_node, szns in teams.items():
            if team_node in G:
                G.add_edge(player_node, team_node,
                           relation="PLAYED_FOR",
                           seasons=",".join(str(s) for s in sorted(set(szns))))
                edge_count += 1

    print(f"  {edge_count:,} PLAYED_FOR edges created")


def add_roster_team_edges(G, roster_lookup):
    """Add PLAYED_FOR edges from roster data.

    This catches players who changed teams (e.g., Orlando Brown Jr. BAL→KC)
    and ensures every Player node has complete team associations across all seasons.
    """
    print("\n── Adding roster-based PLAYED_FOR edges ──")
    added = 0
    updated = 0

    # roster_lookup: gsis_id -> {full_name, position, team, seasons: {year: team}}
    # Actually roster_lookup might be simpler — let's check what we have
    for gsis_id, info in roster_lookup.items():
        player_node = f"PLAYER:{gsis_id}"
        if player_node not in G:
            continue

        # info may have team_seasons: {year: team_abbr} if we stored it,
        # or just a single "team" field. Let's handle both.
        team_seasons = info.get("team_seasons", {})
        if not team_seasons and info.get("team"):
            # Single team entry — just one season/team combo
            team_seasons = {}  # can't do much without per-season data

        for year, team_abbr in team_seasons.items():
            if not team_abbr:
                continue
            team_node = f"TEAM:{team_abbr}"
            if team_node not in G:
                continue

            existing = G.get_edge_data(player_node, team_node)
            if existing and existing.get("relation") == "PLAYED_FOR":
                old_seasons = set(str(existing.get("seasons", "")).split(","))
                if str(year) not in old_seasons:
                    old_seasons.add(str(year))
                    G.add_edge(player_node, team_node,
                               relation="PLAYED_FOR",
                               seasons=",".join(sorted(old_seasons)))
                    updated += 1
            else:
                G.add_edge(player_node, team_node,
                           relation="PLAYED_FOR",
                           seasons=str(year))
                added += 1

    print(f"  {added:,} new PLAYED_FOR edges, {updated:,} updated")


def add_injury_data(con, G, seasons, roster_lookup):
    """Add injury designation edges: Player -[INJURY_DESIGNATION]-> Game.

    Each edge carries the weekly designation (Out, Doubtful, Questionable, etc.)
    so traversals can filter by actual injury status.
    """
    print("\n── Adding injury data ──")
    total = 0
    skipped = 0

    for year in seasons:
        path = file_for("injuries", year)
        if not os.path.exists(path):
            print(f"  {year}: injuries file not found — skipping")
            continue

        try:
            # Inspect available columns first
            cols_info = con.execute(f"DESCRIBE SELECT * FROM '{path}'").fetchall()
            col_names_available = [c[0] for c in cols_info]

            # Build query based on available columns
            # Common columns: season, team, week, gsis_id, full_name,
            #   report_status (Out/Doubtful/Questionable/Probable)
            #   practice_status (DNP/Limited/Full)
            needed = ["season", "week", "gsis_id", "full_name"]
            optional = ["team", "report_status", "practice_status",
                        "date_modified", "game_type"]

            select_cols = list(needed)
            for c in optional:
                if c in col_names_available:
                    select_cols.append(c)

            rows = con.execute(f"""
                SELECT {', '.join(select_cols)}
                FROM '{path}'
                WHERE gsis_id IS NOT NULL
            """).fetchall()

            for row in rows:
                r = dict(zip(select_cols, row))
                gsis_id = r["gsis_id"]
                week = r.get("week")
                team = r.get("team", "")
                report_status = r.get("report_status", "")
                practice_status = r.get("practice_status", "")

                if not gsis_id or not week:
                    skipped += 1
                    continue

                # Find the matching game node
                player_node = f"PLAYER:{gsis_id}"
                if player_node not in G:
                    # Player might not be in graph (e.g., special teams only)
                    skipped += 1
                    continue

                # Find game by team + week + season
                game_node = None
                for node, data in G.nodes(data=True):
                    if data.get("type") != "Game":
                        continue
                    if (data.get("season") == year
                            and data.get("week") == int(week)
                            and (data.get("home_team") == team
                                 or data.get("away_team") == team)):
                        game_node = node
                        break

                if not game_node:
                    skipped += 1
                    continue

                G.add_edge(player_node, game_node, **{
                    "relation": "INJURY_DESIGNATION",
                    "report_status": report_status or "",
                    "practice_status": practice_status or "",
                    "season": year,
                    "week": int(week),
                })
                total += 1

        except Exception as e:
            print(f"  {year}: Error processing injuries — {e}")
            continue

        print(f"  {year}: {total:,} injury edges added so far")

    print(f"  TOTAL: {total:,} injury designation edges ({skipped:,} skipped)")


def add_injury_data_fast(con, G, seasons, roster_lookup):
    """Add injury data using a pre-built game lookup for speed.

    Instead of iterating all Game nodes per injury record, we build
    a (season, week, team) -> game_id index first.
    """
    print("\n── Adding injury data (indexed) ──")

    # Build game lookup: (season, week, team) -> game_id
    game_index = {}
    for node, data in G.nodes(data=True):
        if data.get("type") != "Game":
            continue
        szn = data.get("season", 0)
        wk = data.get("week", 0)
        home = data.get("home_team", "")
        away = data.get("away_team", "")
        if home:
            game_index[(szn, wk, home)] = node
        if away:
            game_index[(szn, wk, away)] = node

    print(f"  Game index built: {len(game_index):,} entries")

    total = 0
    skipped = 0

    for year in seasons:
        path = file_for("injuries", year)
        if not os.path.exists(path):
            print(f"  {year}: injuries file not found — skipping")
            continue

        try:
            cols_info = con.execute(f"DESCRIBE SELECT * FROM '{path}'").fetchall()
            col_names_available = [c[0] for c in cols_info]

            needed = ["season", "week", "gsis_id"]
            optional = ["team", "full_name", "report_status", "practice_status",
                        "date_modified", "game_type"]
            select_cols = list(needed)
            for c in optional:
                if c in col_names_available:
                    select_cols.append(c)

            rows = con.execute(f"""
                SELECT {', '.join(select_cols)}
                FROM '{path}'
                WHERE gsis_id IS NOT NULL
            """).fetchall()

            year_count = 0
            for row in rows:
                r = dict(zip(select_cols, row))
                gsis_id = r["gsis_id"]
                week = r.get("week")
                team = r.get("team", "")
                report_status = r.get("report_status", "")
                practice_status = r.get("practice_status", "")

                if not gsis_id or not week:
                    skipped += 1
                    continue

                player_node = f"PLAYER:{gsis_id}"
                if player_node not in G:
                    # Create Player node from roster lookup (captures linemen, etc.)
                    if gsis_id in roster_lookup:
                        info = roster_lookup[gsis_id]
                        G.add_node(player_node, **{
                            "type": "Player",
                            "name": info["full_name"],
                            "gsis_id": gsis_id,
                            "position": info.get("position", "UNK"),
                        })
                    else:
                        # Use full_name from injury record if available
                        fname = r.get("full_name", "")
                        if fname:
                            G.add_node(player_node, **{
                                "type": "Player",
                                "name": fname,
                                "gsis_id": gsis_id,
                                "position": "UNK",
                            })
                        else:
                            skipped += 1
                            continue

                # Add/update PLAYED_FOR edge for ANY player with a team
                # (not just newly created — players change teams across seasons)
                if team:
                    team_node = f"TEAM:{team}"
                    if team_node in G:
                        # Check if edge already exists
                        existing = G.get_edge_data(player_node, team_node)
                        if existing and existing.get("relation") == "PLAYED_FOR":
                            # Append this season to existing edge
                            old_seasons = set(str(existing.get("seasons", "")).split(","))
                            old_seasons.add(str(year))
                            G.add_edge(player_node, team_node,
                                       relation="PLAYED_FOR",
                                       seasons=",".join(sorted(old_seasons)))
                        else:
                            G.add_edge(player_node, team_node,
                                       relation="PLAYED_FOR",
                                       seasons=str(year))

                game_node = game_index.get((year, int(week), team))
                if not game_node:
                    skipped += 1
                    continue

                G.add_edge(player_node, game_node, **{
                    "relation": "INJURY_DESIGNATION",
                    "report_status": report_status or "",
                    "practice_status": practice_status or "",
                    "season": year,
                    "week": int(week),
                })
                total += 1
                year_count += 1

            print(f"  {year}: {year_count:,} injury edges")

        except Exception as e:
            print(f"  {year}: Error — {e}")

    print(f"  TOTAL: {total:,} injury edges ({skipped:,} skipped)")


def add_participation_data(con, G, seasons):
    """Add participation data as Play node attributes.

    Stores offense_players and defense_players as comma-separated gsis_id
    strings on each Play node. This avoids creating millions of
    PARTICIPATED_IN edges while still enabling lineup-based queries.
    """
    print("\n── Adding participation data (as Play attributes) ──")
    matched = 0
    unmatched = 0

    for year in seasons:
        path = file_for("participation", year)
        if not os.path.exists(path):
            print(f"  {year}: participation file not found — skipping")
            continue

        try:
            # Check available columns
            cols_info = con.execute(f"DESCRIBE SELECT * FROM '{path}'").fetchall()
            col_names_available = [c[0] for c in cols_info]

            # Key columns: game_id (or nflverse_game_id/old_game_id), play_id,
            # offense_players, defense_players
            game_id_col = "game_id"
            for candidate in ["nflverse_game_id", "old_game_id", "game_id"]:
                if candidate in col_names_available:
                    game_id_col = candidate
                    break

            play_id_col = "play_id"
            off_col = "offense_players" if "offense_players" in col_names_available else None
            def_col = "defense_players" if "defense_players" in col_names_available else None

            if not off_col and not def_col:
                # Try alternate column names
                for c in col_names_available:
                    if "offense" in c.lower() and "player" in c.lower():
                        off_col = c
                    if "defense" in c.lower() and "player" in c.lower():
                        def_col = c

            select_parts = [f"{game_id_col} AS gid", f"{play_id_col} AS pid"]
            if off_col:
                select_parts.append(f"{off_col} AS off_players")
            if def_col:
                select_parts.append(f"{def_col} AS def_players")

            rows = con.execute(f"""
                SELECT {', '.join(select_parts)}
                FROM '{path}'
                WHERE {game_id_col} IS NOT NULL
                  AND {play_id_col} IS NOT NULL
            """).fetchall()

            year_matched = 0
            for row in rows:
                gid = row[0]
                pid = int(row[1]) if row[1] is not None else 0
                off_p = row[2] if off_col else ""
                def_p = row[3] if (off_col and def_col) else (row[2] if def_col else "")

                play_node = f"{gid}_{pid}"
                if play_node in G and G.nodes[play_node].get("type") == "Play":
                    if off_p:
                        G.nodes[play_node]["offense_players"] = str(off_p)
                    if def_p:
                        G.nodes[play_node]["defense_players"] = str(def_p)
                    year_matched += 1
                    matched += 1
                else:
                    unmatched += 1

            print(f"  {year}: {year_matched:,} plays enriched with participation")
            del rows
            gc.collect()

        except Exception as e:
            print(f"  {year}: Error — {e}")

    print(f"  TOTAL: {matched:,} plays enriched ({unmatched:,} unmatched)")


def add_snap_count_data(con, G, seasons, roster_lookup):
    """Add snap count data as edges: Player -[SNAP_COUNT]-> Game.

    Each edge carries the player's snap percentage and snap count
    for that game, providing ground truth for actual playing time.
    """
    print("\n── Adding snap count data ──")

    # Build game lookup
    game_index = {}
    for node, data in G.nodes(data=True):
        if data.get("type") != "Game":
            continue
        szn = data.get("season", 0)
        wk = data.get("week", 0)
        home = data.get("home_team", "")
        away = data.get("away_team", "")
        if home:
            game_index[(szn, wk, home)] = node
        if away:
            game_index[(szn, wk, away)] = node

    # Build player name index for fast lookup (avoids scanning all nodes per row)
    name_index = {}
    for node, data in G.nodes(data=True):
        if data.get("type") == "Player":
            name = data.get("name", "")
            if name:
                name_index[name] = node

    print(f"  Player name index: {len(name_index):,} entries")

    total = 0
    skipped = 0

    for year in seasons:
        path = file_for("snap_counts", year)
        if not os.path.exists(path):
            print(f"  {year}: snap_counts file not found — skipping")
            continue

        try:
            cols_info = con.execute(f"DESCRIBE SELECT * FROM '{path}'").fetchall()
            col_names_available = [c[0] for c in cols_info]

            # Common columns: player, pfr_player_id, team, season, week,
            # offense_snaps, offense_pct, defense_snaps, defense_pct,
            # st_snaps, st_pct
            # May also have: game_id, player_name

            # Find the player ID column
            id_col = None
            for candidate in ["pfr_player_id", "player_id", "gsis_id"]:
                if candidate in col_names_available:
                    id_col = candidate
                    break

            name_col = None
            for candidate in ["player", "player_name", "full_name"]:
                if candidate in col_names_available:
                    name_col = candidate
                    break

            needed = ["season", "week", "team"]
            if id_col:
                needed.append(id_col)
            if name_col:
                needed.append(name_col)

            snap_cols = []
            for c in ["offense_snaps", "offense_pct", "defense_snaps",
                       "defense_pct", "st_snaps", "st_pct"]:
                if c in col_names_available:
                    snap_cols.append(c)

            all_cols = needed + snap_cols
            rows = con.execute(f"""
                SELECT {', '.join(all_cols)}
                FROM '{path}'
            """).fetchall()

            year_count = 0
            for row in rows:
                r = dict(zip(all_cols, row))
                season = r.get("season")
                week = r.get("week")
                team = r.get("team", "")
                player_id = r.get(id_col, "") if id_col else ""
                player_name = r.get(name_col, "") if name_col else ""

                if not week or not team:
                    skipped += 1
                    continue

                # Find game
                game_node = game_index.get((year, int(week), team))
                if not game_node:
                    skipped += 1
                    continue

                # Find player node — snap_counts uses pfr_player_id, not gsis_id
                # Use pre-built name index for fast lookup
                player_node = name_index.get(player_name)

                # If not found, try creating from roster lookup by name
                if not player_node and player_name:
                    for gsis_id_candidate, info in roster_lookup.items():
                        if info["full_name"] == player_name:
                            player_node = f"PLAYER:{gsis_id_candidate}"
                            if player_node not in G:
                                G.add_node(player_node, **{
                                    "type": "Player",
                                    "name": player_name,
                                    "gsis_id": gsis_id_candidate,
                                    "position": info.get("position", "UNK"),
                                })
                                name_index[player_name] = player_node
                            break

                if not player_node:
                    skipped += 1
                    continue

                attrs = {
                    "relation": "SNAP_COUNT",
                    "season": year,
                    "week": int(week),
                }
                for sc in snap_cols:
                    val = r.get(sc)
                    if val is not None:
                        attrs[sc] = float(val)

                G.add_edge(player_node, game_node, **attrs)
                total += 1
                year_count += 1

            print(f"  {year}: {year_count:,} snap count edges")
            del rows
            gc.collect()

        except Exception as e:
            print(f"  {year}: Error — {e}")

    print(f"  TOTAL: {total:,} snap count edges ({skipped:,} skipped)")


def print_summary(G):
    """Print a summary of the graph."""
    print(f"\n{'='*60}")
    print("  GRAPH SUMMARY")
    print(f"{'='*60}")
    print(f"  Total nodes: {G.number_of_nodes():,}")
    print(f"  Total edges: {G.number_of_edges():,}")

    # Node type breakdown
    type_counts = {}
    for _, data in G.nodes(data=True):
        t = data.get("type", "Unknown")
        type_counts[t] = type_counts.get(t, 0) + 1

    print(f"\n  Node Types:")
    for t, c in sorted(type_counts.items(), key=lambda x: -x[1]):
        print(f"    {t:<16} {c:>10,}")

    # Edge relation breakdown
    rel_counts = {}
    for _, _, data in G.edges(data=True):
        r = data.get("relation", "Unknown")
        rel_counts[r] = rel_counts.get(r, 0) + 1

    print(f"\n  Edge Relations:")
    for r, c in sorted(rel_counts.items(), key=lambda x: -x[1]):
        print(f"    {r:<24} {c:>10,}")


def main():
    t_start = time.time()
    print("NFL Knowledge Graph v2 — Build")
    print(f"{'='*60}\n")

    # Check data files
    print("Checking data files...")
    seasons = check_data_files()
    print(f"\nBuilding graph for seasons: {seasons}\n")

    # Initialize DuckDB (in-memory)
    con = duckdb.connect()

    # Initialize NetworkX graph
    G = nx.DiGraph()

    # Step 1: Roster lookup
    roster_lookup = load_roster_lookup(con, seasons)

    # Step 2: Game nodes
    build_game_nodes(con, G, seasons)

    # Step 3: Team, Season, Stadium nodes + edges
    build_team_and_season_nodes(G)

    # Step 4: Play nodes + Player edges (the big one)
    build_play_nodes_and_player_edges(con, G, seasons, roster_lookup)

    # Step 5: PLAYED_FOR edges
    add_player_team_edges(G)

    # Step 6: Injury designations
    add_injury_data_fast(con, G, seasons, roster_lookup)

    # Step 7: Participation data (as Play node attributes)
    add_participation_data(con, G, seasons)

    # Step 8: Snap counts
    add_snap_count_data(con, G, seasons, roster_lookup)

    # Step 9: Roster-based PLAYED_FOR edges (catches traded players)
    add_roster_team_edges(G, roster_lookup)

    # Summary
    print_summary(G)

    # Export to GraphML
    print(f"\nExporting to {OUTPUT_FILE}...")
    t_export = time.time()
    nx.write_graphml(G, OUTPUT_FILE)
    size_mb = os.path.getsize(OUTPUT_FILE) / (1024 * 1024)
    print(f"  Saved: {OUTPUT_FILE} ({size_mb:.1f} MB) in {time.time() - t_export:.1f}s")

    total_time = time.time() - t_start
    print(f"\nTotal build time: {total_time:.1f}s")
    print("Done! Next step: python query_graph.py")

    con.close()


if __name__ == "__main__":
    main()
