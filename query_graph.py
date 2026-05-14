"""
query_graph.py — AI-powered query engine for the NFL Knowledge Graph v2.

Supports multi-hop traversal for relational questions that flat tables cannot
answer without pre-planned JOINs:
  - "When Brown was out, what happened to Kelce's targets?"
  - "How did Mahomes' EPA change when playing at Arrowhead vs. away?"
  - "Which defenders intercepted Rodgers the most in 2020?"

Architecture:
  1. Load the GraphML graph into NetworkX
  2. Parse the user's question to identify entities and query type
  3. Extract relevant subgraph context via traversal
  4. Inject structured context into Claude's system prompt
  5. Return Claude's answer grounded in real graph data

Usage:
  python query_graph.py                         # interactive mode
  python query_graph.py "your question here"    # single question
  python query_graph.py --compare "question"    # before/after comparison

Requires:
  ANTHROPIC_API_KEY in environment or .env file
"""

import os
import sys
import json
import time
import argparse
import networkx as nx
from collections import defaultdict

# ── Configuration ────────────────────────────────────────────────────────────
GRAPH_FILE = "nfl_graph_v2.graphml"
MODEL = "claude-sonnet-4-6"
MAX_CONTEXT_PLAYS = 10000  # max plays to include in context per entity


def load_graph(path=GRAPH_FILE):
    """Load the GraphML graph into NetworkX."""
    print(f"Loading graph from {path}...")
    t0 = time.time()
    G = nx.read_graphml(path)
    elapsed = time.time() - t0
    print(f"  {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges loaded in {elapsed:.1f}s")
    return G


def _normalize_name(name):
    """Normalize a player name for matching: lowercase, collapse whitespace, strip suffixes."""
    import re
    name = name.lower().strip()
    name = re.sub(r'\s+', ' ', name)  # collapse multiple spaces
    # Strip common suffixes for matching purposes
    name = re.sub(r'\s+(jr\.?|sr\.?|ii|iii|iv|v)$', '', name, flags=re.IGNORECASE)
    return name


def _is_word_boundary(text, start, end):
    """Check that a match starts and ends at word boundaries.
    Prevents 'eason' from matching inside 'season'."""
    if start > 0 and text[start - 1].isalpha():
        return False
    if end < len(text) and text[end].isalpha():
        return False
    return True


def _fuzzy_find_player(phrase, index_keys, threshold=0.82):
    """Try to fuzzy-match a multi-word phrase against indexed full player names.
    Returns the best matching key or None.

    Example: 'christian mccaffery' → 'christian mccaffrey' (one letter off)
    """
    from difflib import SequenceMatcher
    # Only try against multi-word keys (full names), not abbreviations or last names
    best_match = None
    best_ratio = 0.0
    for key in index_keys:
        if ' ' not in key:
            continue  # skip single-word keys
        if abs(len(key) - len(phrase)) > 4:
            continue  # too different in length
        ratio = SequenceMatcher(None, phrase, key).ratio()
        if ratio > best_ratio and ratio >= threshold:
            best_ratio = ratio
            best_match = key
    return best_match


def build_indexes(G):
    """Pre-build lookup indexes for fast entity matching.

    players_by_name maps each name variant to a LIST of (node_id, priority) tuples.
    Priority: full name > abbreviated name > last name only.
    When multiple players share a key, the caller picks the best match using context.
    """
    indexes = {
        "players_by_name": defaultdict(list),  # lowercase name -> [(node_id, priority, full_name)]
        "players_by_id": {},       # gsis_id -> node_id
        "teams": {},               # abbreviation -> node_id
        "games_by_key": {},        # (season, week, team) -> node_id
        "stadiums": {},            # lowercase name -> node_id
    }

    for node, data in G.nodes(data=True):
        ntype = data.get("type", "")

        if ntype == "Player":
            name = data.get("name", "")
            gsis_id = data.get("gsis_id", "")
            position = data.get("position", "")
            if name:
                norm = _normalize_name(name)
                # Full name gets highest priority (1)
                indexes["players_by_name"][norm].append((node, 1, name, position))
                # Also index the raw lowercase (handles "Jr." in query)
                raw_lower = name.lower().strip()
                if raw_lower != norm:
                    indexes["players_by_name"][raw_lower].append((node, 1, name, position))

                parts = norm.split()
                if len(parts) >= 2:
                    # Last name only — lowest priority (3)
                    last = parts[-1]
                    indexes["players_by_name"][last].append((node, 3, name, position))
                    # Abbreviated name (e.g., "t.kelce") — medium priority (2)
                    abbrev = f"{parts[0][0]}.{parts[-1]}"
                    indexes["players_by_name"][abbrev].append((node, 2, name, position))
            if gsis_id:
                indexes["players_by_id"][gsis_id] = node

        elif ntype == "Team":
            abbr = data.get("abbreviation", "")
            if abbr:
                indexes["teams"][abbr.upper()] = node

        elif ntype == "Game":
            szn = int(data.get("season", 0))
            wk = int(data.get("week", 0))
            home = data.get("home_team", "")
            away = data.get("away_team", "")
            if home:
                indexes["games_by_key"][(szn, wk, home)] = node
            if away:
                indexes["games_by_key"][(szn, wk, away)] = node

        elif ntype == "Stadium":
            sname = data.get("name", "")
            if sname:
                indexes["stadiums"][sname.lower()] = node

    return indexes


# ── Team name aliases for natural language matching ──────────────────────────
TEAM_ALIASES = {
    "chiefs": "KC", "kansas city": "KC",
    "bills": "BUF", "buffalo": "BUF",
    "49ers": "SF", "niners": "SF", "san francisco": "SF",
    "eagles": "PHI", "philadelphia": "PHI",
    "ravens": "BAL", "baltimore": "BAL",
    "bengals": "CIN", "cincinnati": "CIN",
    "cowboys": "DAL", "dallas": "DAL",
    "lions": "DET", "detroit": "DET",
    "dolphins": "MIA", "miami": "MIA",
    "jets": "NYJ", "new york jets": "NYJ",
    "giants": "NYG", "new york giants": "NYG",
    "packers": "GB", "green bay": "GB",
    "bears": "CHI", "chicago": "CHI",
    "vikings": "MIN", "minnesota": "MIN",
    "saints": "NO", "new orleans": "NO",
    "buccaneers": "TB", "bucs": "TB", "tampa bay": "TB", "tampa": "TB",
    "falcons": "ATL", "atlanta": "ATL",
    "panthers": "CAR", "carolina": "CAR",
    "seahawks": "SEA", "seattle": "SEA",
    "rams": "LA", "los angeles rams": "LA",
    "cardinals": "ARI", "arizona": "ARI",
    "chargers": "LAC", "los angeles chargers": "LAC",
    "raiders": "LV", "las vegas": "LV", "oakland": "OAK",
    "broncos": "DEN", "denver": "DEN",
    "steelers": "PIT", "pittsburgh": "PIT",
    "browns": "CLE", "cleveland": "CLE",
    "texans": "HOU", "houston": "HOU",
    "colts": "IND", "indianapolis": "IND",
    "jaguars": "JAX", "jacksonville": "JAX",
    "titans": "TEN", "tennessee": "TEN",
    "commanders": "WAS", "washington": "WAS", "redskins": "WAS",
    "patriots": "NE", "new england": "NE",
}


def _pick_best_player(candidates, question_lower, matched_teams, G):
    """Given multiple player candidates for a name key, pick the best one.

    Disambiguation strategy:
    1. Prefer higher priority (full name match > abbreviated > last name)
    2. Prefer players on teams mentioned in the question
    3. Prefer "skill" positions (QB, WR, TE, RB) over linemen/ST for ambiguous queries
    4. Prefer players with more graph connections (more data = more relevant)
    """
    if len(candidates) == 1:
        return candidates[0][0]  # node_id

    # Score each candidate
    scored = []
    SKILL_POSITIONS = {"QB", "WR", "TE", "RB", "K", "P"}

    for node_id, priority, full_name, position in candidates:
        score = 100 - priority * 10  # priority 1 = 90, 2 = 80, 3 = 70

        # Bonus for team match
        if matched_teams:
            for _, target, edata in G.out_edges(node_id, data=True):
                if edata.get("relation") == "PLAYED_FOR":
                    team_abbr = G.nodes.get(target, {}).get("abbreviation", "")
                    if team_abbr in matched_teams:
                        score += 50

        # Bonus for skill position
        if position.upper() in SKILL_POSITIONS:
            score += 20

        # Bonus for graph connectivity (more edges = more relevant player)
        degree = G.degree(node_id) if node_id in G else 0
        score += min(degree / 100, 30)  # cap at 30 bonus points

        scored.append((score, node_id, full_name))

    scored.sort(reverse=True)
    return scored[0][1]  # return node_id of best match


def find_entities_in_question(question, indexes):
    """Parse a question to find referenced players, teams, etc.

    Handles:
    - Name collisions (Jason Kelce vs Travis Kelce) via disambiguation
    - Whitespace normalization ("Travis  Kelce" → "travis kelce")
    - Suffix handling ("Orlando Brown Jr." matches "orlando brown")
    """
    import re
    # Normalize whitespace in the question for matching
    q_lower = re.sub(r'\s+', ' ', question.lower().strip())

    found = {
        "players": [],
        "teams": [],
        "seasons": [],
    }

    # Find teams FIRST — they help disambiguate players
    matched_team_abbrs = set()
    team_alias_spans = []  # track spans of matched team names to avoid player overlap

    # Common English words that happen to be NFL abbreviations — only match if UPPERCASE
    AMBIGUOUS_ABBRS = {"WAS", "NO", "LA", "NE"}

    for alias, abbr in TEAM_ALIASES.items():
        if alias in q_lower:
            node_id = indexes["teams"].get(abbr)
            if node_id:
                entry = {"node_id": node_id, "match": alias, "abbr": abbr}
                if not any(t["abbr"] == abbr for t in found["teams"]):
                    found["teams"].append(entry)
                    matched_team_abbrs.add(abbr)
                    # Track the span so player matching skips these words
                    start = q_lower.find(alias)
                    team_alias_spans.append((start, start + len(alias)))

    # Also check direct abbreviations — but require UPPERCASE for ambiguous ones
    original_words = question.split()
    for abbr, node_id in indexes["teams"].items():
        # For ambiguous abbreviations (WAS, NO, LA, NE), only match if the
        # word appears in ALL CAPS in the original question
        if abbr in AMBIGUOUS_ABBRS:
            if abbr not in original_words:
                continue
        else:
            if abbr.lower() not in q_lower.split():
                continue
        entry = {"node_id": node_id, "match": abbr, "abbr": abbr}
        if not any(t["abbr"] == abbr for t in found["teams"]):
            found["teams"].append(entry)
            matched_team_abbrs.add(abbr)

    # Find players — two-pass approach:
    #   Pass 1: Match all player names, using team context if available
    #   Pass 2: If multiple players matched and share a team, re-disambiguate
    #           any ambiguous matches using inferred team context
    player_names = sorted(indexes["players_by_name"].keys(), key=len, reverse=True)
    matched_spans = list(team_alias_spans)  # seed with team spans to prevent overlap
    matched_node_ids = set()
    q_normalized = _normalize_name(question)

    # --- Pre-pass: fuzzy-match multi-word phrases in the question ---
    # Extract all consecutive word pairs/triples from the question and try
    # to fuzzy-match them against the full-name index keys. This catches
    # misspellings like "McCaffery" → "McCaffrey".
    q_words = q_lower.split()
    fuzzy_resolved = {}  # start_pos -> (matched_key, start, end)
    all_index_keys = list(indexes["players_by_name"].keys())

    for i in range(len(q_words)):
        for length in [3, 2]:  # try 3-word then 2-word phrases
            if i + length > len(q_words):
                continue
            phrase = ' '.join(q_words[i:i + length])
            # Skip if it already matches exactly
            if phrase in indexes["players_by_name"]:
                continue
            fuzzy_key = _fuzzy_find_player(phrase, all_index_keys)
            if fuzzy_key:
                # Find the position of this phrase in q_lower
                start = q_lower.find(phrase)
                if start >= 0:
                    fuzzy_resolved[start] = (fuzzy_key, start, start + len(phrase))

    # If we found fuzzy matches, process them first (they're high-confidence full-name matches)
    for start_pos in sorted(fuzzy_resolved.keys()):
        fuzzy_key, start, end = fuzzy_resolved[start_pos]
        overlap = False
        for ms, me in matched_spans:
            if start < me and end > ms:
                overlap = True
                break
        if not overlap:
            candidates = indexes["players_by_name"][fuzzy_key]
            node_id = _pick_best_player(candidates, q_lower, matched_team_abbrs,
                                         _GLOBAL_GRAPH)
            if node_id not in matched_node_ids:
                player_name = _GLOBAL_GRAPH.nodes.get(node_id, {}).get("name", fuzzy_key)
                node_data = {"node_id": node_id, "match": fuzzy_key,
                             "resolved_name": player_name,
                             "fuzzy": True}
                found["players"].append(node_data)
                matched_spans.append((start, end))
                matched_node_ids.add(node_id)

    # --- Main pass: exact matching with word-boundary checks ---
    # Track which matches had multiple candidates (ambiguous)
    ambiguous_matches = []  # [(index_in_found, name, candidates)]

    for name in player_names:
        for q_text in [q_lower, q_normalized]:
            if name in q_text:
                start = q_text.find(name)
                end = start + len(name)

                # Word boundary check: prevent "eason" matching inside "season"
                if not _is_word_boundary(q_text, start, end):
                    continue

                overlap = False
                for ms, me in matched_spans:
                    if start < me and end > ms:
                        overlap = True
                        break
                if not overlap:
                    candidates = indexes["players_by_name"][name]
                    node_id = _pick_best_player(candidates, q_lower, matched_team_abbrs,
                                                 _GLOBAL_GRAPH)
                    if node_id not in matched_node_ids:
                        player_name = _GLOBAL_GRAPH.nodes.get(node_id, {}).get("name", name)
                        node_data = {"node_id": node_id, "match": name,
                                     "resolved_name": player_name}
                        found["players"].append(node_data)
                        matched_spans.append((start, end))
                        matched_node_ids.add(node_id)
                        # Track if this was ambiguous
                        if len(candidates) > 1:
                            ambiguous_matches.append(
                                (len(found["players"]) - 1, name, candidates))
                break

    # Pass 2: Infer team context from unambiguous matches, then re-resolve ambiguous ones
    if ambiguous_matches and not matched_team_abbrs:
        # Collect teams from all matched players
        player_teams = defaultdict(set)  # node_id -> set of team abbrs
        for p in found["players"]:
            for _, target, edata in _GLOBAL_GRAPH.out_edges(p["node_id"], data=True):
                if edata.get("relation") == "PLAYED_FOR":
                    team_abbr = _GLOBAL_GRAPH.nodes.get(target, {}).get("abbreviation", "")
                    if team_abbr:
                        player_teams[p["node_id"]].add(team_abbr)

        # Find common teams across all matched players
        all_team_sets = list(player_teams.values())
        if all_team_sets:
            common_teams = all_team_sets[0]
            for ts in all_team_sets[1:]:
                common_teams = common_teams & ts

            # If there's a shared team, re-disambiguate ambiguous matches
            if common_teams:
                inferred_abbrs = common_teams
            else:
                # No common team — use the union as hints
                inferred_abbrs = set()
                for ts in all_team_sets:
                    inferred_abbrs |= ts

            if inferred_abbrs:
                for idx, name, candidates in ambiguous_matches:
                    old_node = found["players"][idx]["node_id"]
                    new_node = _pick_best_player(candidates, q_lower, inferred_abbrs,
                                                  _GLOBAL_GRAPH)
                    if new_node != old_node:
                        new_name = _GLOBAL_GRAPH.nodes.get(new_node, {}).get("name", name)
                        found["players"][idx] = {
                            "node_id": new_node,
                            "match": name,
                            "resolved_name": new_name,
                        }
                        # Update matched_node_ids
                        matched_node_ids.discard(old_node)
                        matched_node_ids.add(new_node)

    # Find seasons
    for year in range(2019, 2024):
        if str(year) in question:
            found["seasons"].append(year)

    return found


# Module-level reference set during graph load so find_entities can access G
_GLOBAL_GRAPH = None


_OFFENSIVE_RELS = ("PASSER", "RECEIVER", "RUSHER")
_DEFENSIVE_RELS = ("SACKED_BY", "INTERCEPTED_BY", "FORCED_FUMBLE_BY",
                   "QB_HIT_BY", "PASS_DEFENDED_BY")


def extract_player_context(G, player_node, indexes, season_filter=None,
                           team_filter=None):
    """Extract rich context about a player from the graph.

    Returns structured data about the player's plays, connections,
    injury history, and snap counts.

    team_filter (abbreviation like "MIN"): when set, only counts plays where
    the player was performing FOR that team — posteam==team for offensive
    relations, defteam==team for defensive ones. Prevents stray phantom
    PLAYED_FOR edges from leaking another team's stats.
    """
    data = G.nodes.get(player_node, {})
    context = {
        "name": data.get("name", player_node),
        "position": data.get("position", ""),
        "gsis_id": data.get("gsis_id", ""),
        "teams": [],
        "stats": defaultdict(lambda: defaultdict(float)),
        "connections": defaultdict(list),
        "injuries": [],
        "snap_counts": [],
    }

    # Outgoing edges from player
    for _, target, edata in G.out_edges(player_node, data=True):
        rel = edata.get("relation", "")
        tdata = G.nodes.get(target, {})

        if rel == "PLAYED_FOR":
            context["teams"].append(tdata.get("abbreviation", target))

        elif rel == "INJURY_DESIGNATION":
            context["injuries"].append({
                "season": edata.get("season", ""),
                "week": edata.get("week", ""),
                "report_status": edata.get("report_status", ""),
                "practice_status": edata.get("practice_status", ""),
                "game": target,
            })

        elif rel == "SNAP_COUNT":
            context["snap_counts"].append({
                "season": edata.get("season", ""),
                "week": edata.get("week", ""),
                "offense_pct": edata.get("offense_pct", ""),
                "defense_pct": edata.get("defense_pct", ""),
                "game": target,
            })

    # Incoming edges to player (Play → Player)
    play_count = 0
    for source, _, edata in G.in_edges(player_node, data=True):
        rel = edata.get("relation", "")
        sdata = G.nodes.get(source, {})

        if sdata.get("type") != "Play":
            continue

        play_season = int(sdata.get("season", 0))
        if season_filter and play_season not in season_filter:
            continue

        # Team filter: only count plays where the player was performing
        # FOR the queried team. Defends against phantom PLAYED_FOR edges
        # (e.g. a WR who forced a single fumble against another team).
        if team_filter:
            if rel in _OFFENSIVE_RELS:
                if sdata.get("posteam", "") != team_filter:
                    continue
            elif rel in _DEFENSIVE_RELS:
                if sdata.get("defteam", "") != team_filter:
                    continue
            else:
                continue

        # NOTE: no manual penalty filtering. nflverse PBP already adjusts
        # the result columns (complete_pass, yards_gained, receiving_yards,
        # passing_yards) for penalty outcomes. Targets are counted as the
        # presence of a receiver_player_id on the play, which matches PFR's
        # convention (defensive-penalty plays count as targets, throwaways
        # / spikes / sacks do not because they have no receiver_player_id).

        if play_count >= MAX_CONTEXT_PLAYS:
            continue
        play_count += 1

        season = str(play_season)

        if rel == "PASSER":
            context["stats"][season]["pass_attempts"] += 1
            context["stats"][season]["passing_yards"] += float(edata.get("passing_yards", 0))
            if sdata.get("complete_pass") == "1" or sdata.get("complete_pass") == 1:
                context["stats"][season]["completions"] += 1
            if sdata.get("pass_touchdown") == "1" or sdata.get("pass_touchdown") == 1:
                context["stats"][season]["pass_tds"] += 1
            if sdata.get("interception") == "1" or sdata.get("interception") == 1:
                context["stats"][season]["interceptions"] += 1
            context["stats"][season]["total_epa"] += float(sdata.get("epa", 0))

            # Track who this QB threw to
            for _, play_target, pe in G.out_edges(source, data=True):
                if pe.get("relation") == "RECEIVER":
                    recv_name = G.nodes.get(play_target, {}).get("name", play_target)
                    context["connections"][f"threw_to_{season}"].append(recv_name)

        elif rel == "RECEIVER":
            context["stats"][season]["targets"] += 1
            if sdata.get("complete_pass") == "1" or sdata.get("complete_pass") == 1:
                context["stats"][season]["receptions"] += 1
                context["stats"][season]["receiving_yards"] += float(sdata.get("yards_gained", 0))
                context["stats"][season]["total_yac"] += float(sdata.get("yards_after_catch", 0))
            context["stats"][season]["total_air_yards"] += float(sdata.get("air_yards", 0))
            if sdata.get("pass_touchdown") == "1" or sdata.get("pass_touchdown") == 1:
                context["stats"][season]["receiving_tds"] += 1
            context["stats"][season]["total_epa"] += float(sdata.get("epa", 0))
            # Track pass depth/location
            pl = sdata.get("pass_length", "")
            if pl:
                context["stats"][season][f"passes_{pl}"] += 1
            ploc = sdata.get("pass_location", "")
            if ploc:
                context["stats"][season][f"passes_{ploc}"] += 1

        elif rel == "RUSHER":
            context["stats"][season]["rush_attempts"] += 1
            context["stats"][season]["rushing_yards"] += float(edata.get("rushing_yards", 0))
            if sdata.get("rush_touchdown") == "1" or sdata.get("rush_touchdown") == 1:
                context["stats"][season]["rush_tds"] += 1
            context["stats"][season]["total_epa"] += float(sdata.get("epa", 0))

        elif rel == "SACKED_BY":
            context["stats"][season]["sacks"] += 1
        elif rel == "INTERCEPTED_BY":
            context["stats"][season]["interceptions_forced"] += 1
        elif rel == "FORCED_FUMBLE_BY":
            context["stats"][season]["forced_fumbles"] += 1
        elif rel == "QB_HIT_BY":
            context["stats"][season]["qb_hits"] += 1
        elif rel == "PASS_DEFENDED_BY":
            context["stats"][season]["passes_defended"] += 1

    return context


def _safe_float(val, default=0.0):
    """Safely convert a value to float, handling strings, None, empty strings."""
    if val is None or val == "":
        return default
    try:
        return float(val)
    except (ValueError, TypeError):
        return default


def extract_injury_correlation_context(G, injured_player_node, affected_player_node, indexes):
    """Extract context for injury correlation questions.

    This is the key multi-hop traversal:
    1. Find the SHARED team+seasons between the two players
    2. Find games in those seasons where the injured player was OUT
    3. Find plays in those games involving the affected player
    4. Compare with games where the injured player was present
    5. Return both sets for the AI to analyze

    Example: "When Brown was out, what happened to Kelce?"
    """
    injured_data = G.nodes.get(injured_player_node, {})
    affected_data = G.nodes.get(affected_player_node, {})

    context = {
        "injured_player": injured_data.get("name", injured_player_node),
        "affected_player": affected_data.get("name", affected_player_node),
        "games_out": [],
        "games_present": [],
        "stats_when_out": defaultdict(float),
        "stats_when_present": defaultdict(float),
    }

    # Step 0: Find SHARED team+seasons between the two players
    # This prevents mixing BAL-era Brown games with KC-era Kelce games
    def get_team_seasons(player_node):
        """Return {team_abbr: set_of_seasons} for a player."""
        ts = defaultdict(set)
        for _, target, edata in G.out_edges(player_node, data=True):
            if edata.get("relation") == "PLAYED_FOR":
                abbr = G.nodes.get(target, {}).get("abbreviation", "")
                if abbr:
                    seasons_str = str(edata.get("seasons", ""))
                    for s in seasons_str.split(","):
                        s = s.strip()
                        if s:
                            try:
                                ts[abbr].add(int(s))
                            except ValueError:
                                pass
        return ts

    injured_ts = get_team_seasons(injured_player_node)
    affected_ts = get_team_seasons(affected_player_node)

    # Find overlapping team+seasons
    shared_team = None
    shared_seasons = set()
    for team, i_seasons in injured_ts.items():
        if team in affected_ts:
            overlap = i_seasons & affected_ts[team]
            if overlap:
                shared_team = team
                shared_seasons = overlap
                break  # use the first shared team found

    if not shared_team:
        # No shared team — can't do meaningful injury correlation
        print(f"  [injury-correlation] No shared team between {context['injured_player']} and {context['affected_player']}")
        print(f"    Injured teams: {dict(injured_ts)}")
        print(f"    Affected teams: {dict(affected_ts)}")
        return context

    print(f"  [injury-correlation] Shared team: {shared_team}, seasons: {sorted(shared_seasons)}")

    # Step 1: Find games for the shared team in shared seasons
    shared_games = set()
    for game_node, gdata in G.nodes(data=True):
        if gdata.get("type") != "Game":
            continue
        season = int(gdata.get("season", 0))
        if season not in shared_seasons:
            continue
        if gdata.get("home_team") == shared_team or gdata.get("away_team") == shared_team:
            shared_games.add(game_node)

    print(f"  [injury-correlation] {len(shared_games)} games for {shared_team} in shared seasons")

    # Step 2: Find games where the injured player was OUT
    out_games = set()
    injured_snap_games = set()  # games where player has a snap count entry

    for _, target, edata in G.out_edges(injured_player_node, data=True):
        rel = edata.get("relation", "")

        if rel == "INJURY_DESIGNATION":
            status = str(edata.get("report_status", "")).lower()
            if status in ("out", "dnp", "inactive"):
                if target in shared_games:
                    out_games.add(target)

        elif rel == "SNAP_COUNT":
            if target in shared_games:
                injured_snap_games.add(target)
                off_pct = _safe_float(edata.get("offense_pct", 0))
                def_pct = _safe_float(edata.get("defense_pct", 0))
                if off_pct == 0 and def_pct == 0:
                    out_games.add(target)

    # Also consider: games in shared set where player has NO snap count at all
    # (no snap count entry = didn't play that game)
    games_without_snaps = shared_games - injured_snap_games
    # But only add these if we also don't have an injury designation for them
    # (to avoid false positives from missing data)
    games_with_any_data = set()
    for _, target, edata in G.out_edges(injured_player_node, data=True):
        if target in shared_games:
            games_with_any_data.add(target)

    # Games with no data at all likely mean the player wasn't on the active roster
    no_data_games = shared_games - games_with_any_data
    out_games |= no_data_games

    present_games = shared_games - out_games

    print(f"  [injury-correlation] {len(out_games)} games OUT, {len(present_games)} games PRESENT")

    # Step 3: Get affected player's plays in out-games vs present-games
    plays_checked = 0
    plays_matched = 0
    for source, _, edata in G.in_edges(affected_player_node, data=True):
        rel = edata.get("relation", "")
        sdata = G.nodes.get(source, {})
        if sdata.get("type") != "Play":
            continue

        # Only consider plays in shared seasons
        play_season = int(sdata.get("season", 0))
        if play_season not in shared_seasons:
            continue

        # Skip plays nullified by accepted offensive penalties
        if str(sdata.get("penalty", "0")) in ("1", "1.0"):
            pen_team = sdata.get("penalty_team", "")
            posteam = sdata.get("posteam", "")
            if pen_team and posteam and pen_team == posteam:
                continue

        plays_checked += 1

        # Find which game this play belongs to (Game --HAS_PLAY--> Play)
        play_game = None
        for gs, _, ge in G.in_edges(source, data=True):
            if ge.get("relation") == "HAS_PLAY":
                play_game = gs
                break

        if not play_game or play_game not in shared_games:
            continue

        plays_matched += 1
        bucket = "out" if play_game in out_games else "present"
        stats = context[f"stats_when_{bucket}"]

        if rel == "RECEIVER":
            stats["targets"] += 1
            if sdata.get("complete_pass") in ("1", 1, "1.0"):
                stats["receptions"] += 1
                stats["receiving_yards"] += _safe_float(sdata.get("yards_gained", 0))
                stats["yac"] += _safe_float(sdata.get("yards_after_catch", 0))
            stats["air_yards"] += _safe_float(sdata.get("air_yards", 0))
            stats["epa"] += _safe_float(sdata.get("epa", 0))
            pl = sdata.get("pass_length", "")
            if pl:
                stats[f"passes_{pl}"] += 1

        elif rel == "PASSER":
            stats["pass_attempts"] += 1
            if sdata.get("complete_pass") in ("1", 1, "1.0"):
                stats["completions"] += 1
            stats["passing_yards"] += _safe_float(edata.get("passing_yards", 0))
            stats["epa"] += _safe_float(sdata.get("epa", 0))

        elif rel == "RUSHER":
            stats["rush_attempts"] += 1
            stats["rushing_yards"] += _safe_float(edata.get("rushing_yards", 0))
            stats["epa"] += _safe_float(sdata.get("epa", 0))

    context["games_out_count"] = len(out_games)
    context["games_present_count"] = len(present_games)
    context["shared_team"] = shared_team
    context["shared_seasons"] = sorted(shared_seasons)

    print(f"  [injury-correlation] Checked {plays_checked} plays, {plays_matched} in shared games")
    print(f"  [injury-correlation] Stats when OUT: {dict(context['stats_when_out'])}")
    print(f"  [injury-correlation] Stats when PRESENT: {dict(context['stats_when_present'])}")

    return context


_STAT_INTENT_KEYWORDS = (
    "intercept", "sack", "fumble", "qb hit", "pass defend",
    "rush", "carry", "carries", "running",
    "receiv", "target", "catch", "reception",
    "pass", "throw", "quarterback", "completion", "qb",
    "yard", "touchdown", " td", "tackle", "pressure",
    "led", "leader", "most", "best", "top", "league",
)


def _question_has_stat_intent(q_lower):
    """True if the question looks like a stat leaderboard query."""
    return any(w in q_lower for w in _STAT_INTENT_KEYWORDS)


def _detect_query_intent(q_lower):
    """Bucket the question into offensive/defensive categories."""
    is_defensive = any(w in q_lower for w in [
        "sack", "intercept", "fumble", "qb hit", "pass defend",
        "defense", "defensive", "tackle", "pressure"
    ])
    is_rushing = any(w in q_lower for w in [
        "rush", "running", "carry", "carries"
    ])
    is_receiving = any(w in q_lower for w in [
        "receiv", "target", "catch", "reception", "route"
    ])
    is_passing = any(w in q_lower for w in [
        "throw", "thrown", "quarterback", "completion", "passing"
    ]) or (" qb" in q_lower and not is_defensive)
    return is_defensive, is_rushing, is_receiving, is_passing


def _pick_sort(q_lower, is_defensive, is_rushing, is_receiving, is_passing):
    """Pick a sort key + label based on the specific stat the question asked about."""
    if is_defensive:
        if "sack" in q_lower:
            return (lambda p: p["totals"].get("sacks", 0)), "sacks"
        if "intercept" in q_lower:
            return (lambda p: p["totals"].get("interceptions_forced", 0)), "interceptions"
        if "fumble" in q_lower:
            return (lambda p: p["totals"].get("forced_fumbles", 0)), "forced_fumbles"
        if "qb hit" in q_lower or "pressure" in q_lower:
            return (lambda p: p["totals"].get("qb_hits", 0)), "qb_hits"
        return (lambda p: (p["totals"].get("sacks", 0)
                           + p["totals"].get("interceptions_forced", 0)
                           + p["totals"].get("forced_fumbles", 0)
                           + p["totals"].get("qb_hits", 0))), "defensive_impact"
    if is_rushing:
        if "yard" in q_lower:
            return (lambda p: p["totals"].get("rushing_yards", 0)), "rushing_yards"
        if "td" in q_lower or "touchdown" in q_lower:
            return (lambda p: p["totals"].get("rush_tds", 0)), "rush_tds"
        if "carry" in q_lower or "carries" in q_lower or "attempt" in q_lower:
            return (lambda p: p["totals"].get("rush_attempts", 0)), "rush_attempts"
        return (lambda p: p["totals"].get("rushing_yards", 0)), "rushing_yards"
    if is_receiving:
        if "target" in q_lower:
            return (lambda p: p["totals"].get("targets", 0)), "targets"
        if "yard" in q_lower:
            return (lambda p: p["totals"].get("receiving_yards", 0)), "receiving_yards"
        if "td" in q_lower or "touchdown" in q_lower:
            return (lambda p: p["totals"].get("receiving_tds", 0)), "receiving_tds"
        return (lambda p: p["totals"].get("receptions", 0)), "receptions"
    if is_passing:
        if "yard" in q_lower:
            return (lambda p: p["totals"].get("passing_yards", 0)), "passing_yards"
        if "td" in q_lower or "touchdown" in q_lower:
            return (lambda p: p["totals"].get("pass_tds", 0)), "pass_tds"
        if "completion" in q_lower:
            return (lambda p: p["totals"].get("completions", 0)), "completions"
        return (lambda p: p["totals"].get("passing_yards", 0)), "passing_yards"
    return (lambda p: sum(v for v in p["totals"].values()
                          if isinstance(v, (int, float)))), "all_stats"


def extract_team_context(G, team_node, indexes, season_filter=None, question_hint=""):
    """Aggregate per-team stats for a team-only question like
    'Who led the Vikings in targets in 2023?'

    Walks PLAYED_FOR edges into the team node, then collects each such
    player's stats with team_filter=team_abbr so phantom edges don't
    contaminate the totals.
    """
    team_data = G.nodes.get(team_node, {})
    team_name = team_data.get("name", team_data.get("abbreviation", team_node))
    team_abbr = team_data.get("abbreviation", team_node.replace("TEAM:", ""))

    target_seasons = set(season_filter) if season_filter else set()
    if not target_seasons:
        import re
        years = re.findall(r'\b(20[12]\d)\b', question_hint)
        if years:
            target_seasons = {int(y) for y in years}

    # Players who PLAYED_FOR this team in relevant seasons
    player_nodes = []
    for source, _, edata in G.in_edges(team_node, data=True):
        if edata.get("relation") != "PLAYED_FOR":
            continue
        seasons_str = edata.get("seasons", "")
        player_seasons = set()
        if seasons_str:
            for s in str(seasons_str).split(","):
                try:
                    player_seasons.add(int(float(s)))
                except (ValueError, TypeError):
                    pass
        if target_seasons:
            overlap = player_seasons & target_seasons
            if overlap:
                player_nodes.append((source, overlap))
        else:
            player_nodes.append((source, player_seasons))

    q_lower = question_hint.lower()
    is_def, is_rush, is_rec, is_pass = _detect_query_intent(q_lower)

    player_stats = []
    for player_node, active_seasons in player_nodes:
        ctx = extract_player_context(
            G, player_node, indexes,
            season_filter=active_seasons if target_seasons else None,
            team_filter=team_abbr,
        )
        totals = defaultdict(float)
        for season_str, stats in ctx["stats"].items():
            try:
                s_int = int(season_str)
            except ValueError:
                continue
            if target_seasons and s_int not in target_seasons:
                continue
            for k, v in stats.items():
                totals[k] += v
        if not totals:
            continue

        if is_def:
            has_relevant = any(totals.get(k, 0) > 0 for k in [
                "sacks", "interceptions_forced", "forced_fumbles",
                "qb_hits", "passes_defended"])
        elif is_rush:
            has_relevant = totals.get("rush_attempts", 0) > 0
        elif is_rec:
            has_relevant = totals.get("targets", 0) > 0
        elif is_pass:
            has_relevant = totals.get("pass_attempts", 0) > 0
        else:
            has_relevant = True
        if not has_relevant:
            continue

        player_stats.append({
            "name": ctx["name"],
            "position": ctx["position"],
            "node_id": player_node,
            "totals": dict(totals),
        })

    sort_key, sort_label = _pick_sort(q_lower, is_def, is_rush, is_rec, is_pass)
    player_stats.sort(key=sort_key, reverse=True)
    player_stats = player_stats[:25]

    # Per-stat top-5 lists so the prompt explicitly answers "who led in X"
    # for each relevant stat — prevents extrapolating leader-by-targets to
    # leader-by-yards/TDs/etc.
    if is_def:
        leader_stats = ["sacks", "interceptions_forced", "forced_fumbles",
                        "qb_hits", "passes_defended"]
    elif is_rush:
        leader_stats = ["rush_attempts", "rushing_yards", "rush_tds"]
    elif is_rec:
        leader_stats = ["targets", "receptions", "receiving_yards", "receiving_tds"]
    elif is_pass:
        leader_stats = ["pass_attempts", "completions", "passing_yards",
                        "pass_tds", "interceptions"]
    else:
        leader_stats = []

    leaderboards = {}
    for stat in leader_stats:
        ranked = [(p["name"], p["totals"].get(stat, 0)) for p in player_stats
                  if p["totals"].get(stat, 0) > 0]
        ranked.sort(key=lambda x: x[1], reverse=True)
        if ranked:
            leaderboards[stat] = ranked[:5]

    return {
        "team_name": team_name,
        "team_abbr": team_abbr,
        "seasons": sorted(target_seasons) if target_seasons else [],
        "players": player_stats,
        "sort_label": sort_label,
        "leaderboards": leaderboards,
    }


def extract_league_context(G, indexes, season_filter=None, question_hint=""):
    """League-wide leaderboards for questions with no specific team or player,
    e.g. 'Who led the NFL in interceptions in 2023?'"""
    q_lower = question_hint.lower()
    is_def, is_rush, is_rec, is_pass = _detect_query_intent(q_lower)
    if not (is_def or is_rush or is_rec or is_pass):
        is_def = is_rush = is_rec = is_pass = True

    target_seasons = set(season_filter) if season_filter else None
    player_totals = defaultdict(lambda: defaultdict(float))

    for play_node, pdata in G.nodes(data=True):
        if pdata.get("type") != "Play":
            continue
        try:
            play_season = int(pdata.get("season", 0))
        except (ValueError, TypeError):
            play_season = 0
        if target_seasons and play_season not in target_seasons:
            continue

        complete = pdata.get("complete_pass") in ("1", 1, "1.0")
        pass_td = pdata.get("pass_touchdown") in ("1", 1, "1.0")
        rush_td = pdata.get("rush_touchdown") in ("1", 1, "1.0")

        for _, player_node, edata in G.out_edges(play_node, data=True):
            tdata = G.nodes.get(player_node, {})
            if tdata.get("type") != "Player":
                continue
            rel = edata.get("relation", "")
            totals = player_totals[player_node]
            if rel == "RECEIVER":
                totals["targets"] += 1
                if complete:
                    totals["receptions"] += 1
                    totals["receiving_yards"] += _safe_float(pdata.get("yards_gained", 0))
                if pass_td:
                    totals["receiving_tds"] += 1
            elif rel == "PASSER":
                totals["pass_attempts"] += 1
                totals["passing_yards"] += _safe_float(edata.get("passing_yards", 0))
                if complete:
                    totals["completions"] += 1
                if pass_td:
                    totals["pass_tds"] += 1
            elif rel == "RUSHER":
                totals["rush_attempts"] += 1
                totals["rushing_yards"] += _safe_float(edata.get("rushing_yards", 0))
                if rush_td:
                    totals["rush_tds"] += 1
            elif rel == "SACKED_BY":
                totals["sacks"] += 1
            elif rel == "INTERCEPTED_BY":
                totals["interceptions"] += 1
            elif rel == "FORCED_FUMBLE_BY":
                totals["forced_fumbles"] += 1
            elif rel == "QB_HIT_BY":
                totals["qb_hits"] += 1
            elif rel == "PASS_DEFENDED_BY":
                totals["passes_defended"] += 1

    leader_stats = []
    if is_def:
        leader_stats += ["interceptions", "sacks", "forced_fumbles",
                         "qb_hits", "passes_defended"]
    if is_rush:
        leader_stats += ["rushing_yards", "rush_attempts", "rush_tds"]
    if is_rec:
        leader_stats += ["receiving_yards", "targets", "receptions", "receiving_tds"]
    if is_pass:
        leader_stats += ["passing_yards", "pass_attempts", "completions", "pass_tds"]

    leaderboards = {}
    for stat in leader_stats:
        ranked = []
        for player_node, totals in player_totals.items():
            val = totals.get(stat, 0)
            if val <= 0:
                continue
            pdata = G.nodes[player_node]
            name = pdata.get("name", player_node)
            pos = pdata.get("position", "")
            teams = set()
            for _, tn, edd in G.out_edges(player_node, data=True):
                if edd.get("relation") == "PLAYED_FOR":
                    abbr = G.nodes.get(tn, {}).get("abbreviation", "")
                    if abbr:
                        teams.add(abbr)
            ranked.append((name, pos, val, "/".join(sorted(teams))))
        ranked.sort(key=lambda x: x[2], reverse=True)
        if ranked:
            leaderboards[stat] = ranked[:10]

    return {
        "seasons": sorted(target_seasons) if target_seasons else [],
        "leaderboards": leaderboards,
    }


def format_context_for_prompt(entities, G, indexes, question=""):
    """Format extracted context into a structured text block for the AI prompt."""
    sections = []

    for player in entities.get("players", []):
        node_id = player["node_id"]
        ctx = extract_player_context(G, node_id, indexes)

        parts = [f"\n=== Player: {ctx['name']} ==="]
        parts.append(f"Position: {ctx['position']}")
        parts.append(f"Teams: {', '.join(ctx['teams'])}")

        # Season stats
        for season in sorted(ctx["stats"].keys()):
            stats = ctx["stats"][season]
            parts.append(f"\n  [{season} Season]")
            for stat, val in sorted(stats.items()):
                if isinstance(val, float) and val == int(val):
                    parts.append(f"    {stat}: {int(val)}")
                elif isinstance(val, float):
                    parts.append(f"    {stat}: {val:.1f}")
                else:
                    parts.append(f"    {stat}: {val}")

        # Top connections
        for key in sorted(ctx["connections"].keys()):
            names = ctx["connections"][key]
            from collections import Counter
            top = Counter(names).most_common(10)
            parts.append(f"\n  {key}: {', '.join(f'{n} ({c})' for n, c in top)}")

        # Injuries
        if ctx["injuries"]:
            out_weeks = [i for i in ctx["injuries"]
                         if str(i["report_status"]).lower() in ("out", "dnp")]
            q_weeks = [i for i in ctx["injuries"]
                       if str(i["report_status"]).lower() in ("questionable", "doubtful")]
            if out_weeks:
                parts.append(f"\n  Missed games (Out/DNP): {len(out_weeks)} weeks")
                for i in out_weeks[:20]:
                    parts.append(f"    Season {i['season']} Week {i['week']}: {i['report_status']}")
            if q_weeks:
                parts.append(f"  Injury reports (Q/D): {len(q_weeks)} weeks")

        sections.append("\n".join(parts))

    # Check for injury correlation queries (two players mentioned)
    if len(entities.get("players", [])) >= 2:
        p1 = entities["players"][0]["node_id"]
        p2 = entities["players"][1]["node_id"]

        for inj_node, aff_node in [(p1, p2), (p2, p1)]:
            corr = extract_injury_correlation_context(G, inj_node, aff_node, indexes)
            shared = corr.get("shared_team", "")
            shared_szns = corr.get("shared_seasons", [])

            if not shared:
                continue

            parts = [f"\n=== Injury Correlation: {corr['injured_player']} OUT → Impact on {corr['affected_player']} ==="]
            parts.append(f"Shared team: {shared} (seasons: {', '.join(str(s) for s in shared_szns)})")
            parts.append(f"Games {corr['injured_player']} was OUT: {corr['games_out_count']}")
            parts.append(f"Games {corr['injured_player']} was PRESENT: {corr['games_present_count']}")

            if corr["stats_when_out"]:
                parts.append(f"\n  {corr['affected_player']}'s stats WHEN {corr['injured_player']} was OUT:")
                for k, v in sorted(corr["stats_when_out"].items()):
                    parts.append(f"    {k}: {v:.1f}" if isinstance(v, float) else f"    {k}: {v}")

                # Per-game averages
                if corr["games_out_count"] > 0:
                    parts.append(f"\n  Per-game averages when OUT ({corr['games_out_count']} games):")
                    for k, v in sorted(corr["stats_when_out"].items()):
                        if isinstance(v, (int, float)) and not k.startswith("passes_"):
                            avg = v / corr["games_out_count"]
                            parts.append(f"    {k}/game: {avg:.1f}")

            if corr["stats_when_present"]:
                parts.append(f"\n  {corr['affected_player']}'s stats WHEN {corr['injured_player']} was PRESENT:")
                for k, v in sorted(corr["stats_when_present"].items()):
                    parts.append(f"    {k}: {v:.1f}" if isinstance(v, float) else f"    {k}: {v}")

                if corr["games_present_count"] > 0:
                    parts.append(f"\n  Per-game averages when PRESENT ({corr['games_present_count']} games):")
                    for k, v in sorted(corr["stats_when_present"].items()):
                        if isinstance(v, (int, float)) and not k.startswith("passes_"):
                            avg = v / corr["games_present_count"]
                            parts.append(f"    {k}/game: {avg:.1f}")

            if corr["games_out_count"] == 0 and corr["games_present_count"] > 0:
                parts.append(f"\n  Note: {corr['injured_player']} was present for all {corr['games_present_count']} shared-team games. No absence data found.")

            sections.append("\n".join(parts))

    # ── Team-level context (when a team is named with at most one player) ──
    teams_in_question = entities.get("teams", [])
    players_in_question = entities.get("players", [])

    if teams_in_question and len(players_in_question) <= 1:
        season_filter = entities.get("seasons") or None
        for team_ent in teams_in_question:
            team_node = team_ent.get("node_id", "")
            if not team_node or team_node not in G:
                continue
            team_ctx = extract_team_context(G, team_node, indexes,
                                             season_filter=season_filter,
                                             question_hint=question)
            if not team_ctx["players"]:
                continue

            season_label = (", ".join(str(s) for s in team_ctx["seasons"])
                            if team_ctx["seasons"] else "2019-2023")
            parts = [f"\n=== Team: {team_ctx['team_name']} ({team_ctx['team_abbr']}) — {season_label} ==="]
            sort_label = team_ctx.get("sort_label", "")
            if sort_label:
                parts.append(f"Players ranked by: {sort_label} (descending)")

            leaderboards = team_ctx.get("leaderboards", {})
            if leaderboards:
                parts.append("\n  Per-stat leaders (each stat ranked independently):")
                for stat, ranked in leaderboards.items():
                    entries = ", ".join(
                        f"{name} ({int(v) if v == int(v) else round(v, 1)})"
                        for name, v in ranked
                    )
                    parts.append(f"    Top {stat}: {entries}")

            parts.append("\n  Full per-player stats:")
            for rank, ps in enumerate(team_ctx["players"], 1):
                stat_strs = []
                for k, v in sorted(ps["totals"].items()):
                    if v == 0:
                        continue
                    if isinstance(v, float) and v == int(v):
                        stat_strs.append(f"{k}: {int(v)}")
                    elif isinstance(v, float):
                        stat_strs.append(f"{k}: {v:.1f}")
                    else:
                        stat_strs.append(f"{k}: {v}")
                if stat_strs:
                    parts.append(f"  {rank}. {ps['name']} ({ps['position']}): {', '.join(stat_strs)}")

            sections.append("\n".join(parts))

    # ── League-wide leaderboard (no team or player, but stat keywords) ──
    if (not players_in_question and not teams_in_question
            and _question_has_stat_intent(question.lower())):
        season_filter = entities.get("seasons") or None
        league_ctx = extract_league_context(G, indexes,
                                             season_filter=season_filter,
                                             question_hint=question)
        if league_ctx["leaderboards"]:
            season_label = (", ".join(str(s) for s in league_ctx["seasons"])
                            if league_ctx["seasons"] else "2019-2023")
            parts = [f"\n=== League-wide leaderboards — {season_label} ==="]
            parts.append("Per-stat leaders across all 32 teams "
                         "(each stat ranked independently):")
            for stat, ranked in league_ctx["leaderboards"].items():
                parts.append(f"\n  Top {stat}:")
                for rank, (name, pos, val, team) in enumerate(ranked, 1):
                    val_str = str(int(val)) if val == int(val) else f"{val:.1f}"
                    team_str = f" — {team}" if team else ""
                    pos_str = f" ({pos})" if pos else ""
                    parts.append(f"    {rank}. {name}{pos_str}{team_str}: {val_str}")
            sections.append("\n".join(parts))

    return "\n".join(sections)


def build_system_prompt(context_text):
    """Build the system prompt with injected graph context."""
    return f"""You are an NFL analytics expert with access to a Contextual Knowledge Graph (CKG)
built from nflverse play-by-play, injury, participation, and snap count data
for the 2019–2023 NFL regular seasons.

IMPORTANT RULES:
- Use ONLY the data provided below to answer questions. Do not rely on general knowledge.
- All statistics are REGULAR SEASON ONLY (no playoffs).
- Plays flagged as deleted (challenged/nullified) have been excluded.
- If the data doesn't contain enough information, say so explicitly.
- When comparing injury impact, note sample sizes (games out vs present).
- Show your work: cite specific numbers from the data.

DATA FROM THE KNOWLEDGE GRAPH:
{context_text}

Answer the question using this data. Be specific, cite numbers, and note
any caveats about sample size or data limitations."""


def query_with_context(question, G, indexes, api_key):
    """Answer a question using graph context + Claude API."""
    import anthropic

    # Find entities
    entities = find_entities_in_question(question, indexes)

    # Bail out only when there's neither a matched entity nor any stat
    # keyword — otherwise league-wide questions ("who led the NFL in
    # interceptions in 2023?") would be rejected even though we can answer.
    if (not entities["players"] and not entities["teams"]
            and not _question_has_stat_intent(question.lower())):
        return ("I couldn't identify any players, teams, or stat keywords in "
                "your question. Try mentioning specific player names, team "
                "names, or a stat like 'interceptions', 'targets', 'sacks'.")

    # Show resolved entities for debugging
    for p in entities["players"]:
        resolved = p.get("resolved_name", p.get("match", "?"))
        print(f"  -> Matched '{p['match']}' -> {resolved} ({p['node_id']})")
    for t in entities["teams"]:
        print(f"  -> Matched team '{t['match']}' -> {t['abbr']}")

    # Extract context
    context_text = format_context_for_prompt(entities, G, indexes, question=question)

    if not context_text.strip():
        return "I found the entities but couldn't extract meaningful context from the graph. The players or teams may not have enough data in the 2019-2023 regular season scope."

    # Build prompt and call Claude
    system_prompt = build_system_prompt(context_text)

    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model=MODEL,
        max_tokens=2000,
        system=system_prompt,
        messages=[{"role": "user", "content": question}],
    )

    return response.content[0].text


def query_without_context(question, api_key):
    """Answer a question WITHOUT graph context (for before/after comparison)."""
    import anthropic

    system_prompt = """You are an NFL analytics expert. Answer the following question
about NFL statistics from the 2019-2023 regular seasons. Use your general knowledge."""

    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model=MODEL,
        max_tokens=2000,
        system=system_prompt,
        messages=[{"role": "user", "content": question}],
    )

    return response.content[0].text


def run_comparison(question, G, indexes, api_key):
    """Run a before/after comparison: same question with and without graph context."""
    print(f"\n{'='*60}")
    print(f"  QUESTION: {question}")
    print(f"{'='*60}")

    print(f"\n── WITHOUT Graph Context (baseline) ──\n")
    answer_without = query_without_context(question, api_key)
    print(answer_without)

    print(f"\n── WITH Graph Context (CKG-enhanced) ──\n")
    answer_with = query_with_context(question, G, indexes, api_key)
    print(answer_with)

    print(f"\n{'='*60}")
    print("  The CKG-enhanced answer uses specific data from the graph,")
    print("  while the baseline relies on general training knowledge.")
    print(f"{'='*60}")


def interactive_mode(G, indexes, api_key):
    """Run an interactive question-answer loop."""
    print(f"\n{'='*60}")
    print("  NFL Knowledge Graph v2 — Interactive Query Mode")
    print("  Data: 2019–2023 Regular Season (4 sources)")
    print(f"{'='*60}")
    print("  Commands:")
    print("    Type a question about NFL players, teams, or stats")
    print("    'compare: <question>' for before/after comparison")
    print("    'entities: <question>' to see matched entities")
    print("    'quit' or 'exit' to stop\n")

    while True:
        try:
            question = input("Q: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        if question.lower().startswith("compare:"):
            q = question[len("compare:"):].strip()
            run_comparison(q, G, indexes, api_key)
            continue

        if question.lower().startswith("entities:"):
            q = question[len("entities:"):].strip()
            entities = find_entities_in_question(q, indexes)
            print(f"\nMatched entities:")
            for ptype, items in entities.items():
                if items:
                    print(f"  {ptype}: {json.dumps(items, indent=4)}")
            print()
            continue

        print()
        answer = query_with_context(question, G, indexes, api_key)
        print(answer)
        print()


def main():
    parser = argparse.ArgumentParser(description="NFL Knowledge Graph v2 — Query Engine")
    parser.add_argument("question", nargs="?", help="Question to answer")
    parser.add_argument("--compare", action="store_true",
                        help="Run before/after comparison")
    parser.add_argument("--graph", default=GRAPH_FILE,
                        help=f"Path to GraphML file (default: {GRAPH_FILE})")
    args = parser.parse_args()

    # Load API key
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        # Try .env file
        env_path = os.path.join(os.path.dirname(__file__), ".env")
        if os.path.exists(env_path):
            with open(env_path) as f:
                for line in f:
                    if line.strip().startswith("ANTHROPIC_API_KEY"):
                        api_key = line.strip().split("=", 1)[1].strip().strip('"')
    if not api_key:
        print("ERROR: Set ANTHROPIC_API_KEY in environment or .env file")
        sys.exit(1)

    # Load graph
    global _GLOBAL_GRAPH
    G = load_graph(args.graph)
    _GLOBAL_GRAPH = G
    indexes = build_indexes(G)

    print(f"  Indexed: {len(indexes['players_by_name']):,} player names, "
          f"{len(indexes['teams'])} teams")

    if args.question:
        if args.compare:
            run_comparison(args.question, G, indexes, api_key)
        else:
            answer = query_with_context(args.question, G, indexes, api_key)
            print(f"\n{answer}")
    else:
        interactive_mode(G, indexes, api_key)


if __name__ == "__main__":
    main()
