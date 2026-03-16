"""
Scrape the 2026 NCAA Men's Tournament bracket from ESPN's unofficial API.
Writes: data/raw/bracket.json

HOW THIS FILE FITS IN THE PIPELINE:
  ESPN API (or manual fallback)
      → scrape_bracket.py
          → bracket.json   (used by feature_engineering.py, predict.py, monte_carlo.py, build.py)

WHAT DOES "BRACKET" MEAN HERE?
  The NCAA tournament starts with 64 teams organized into 4 regions:
  East, West, South, and Midwest.

  Each region has 16 teams ranked 1-16 (their "seed"). Lower seed = better team.
  The bracket dictates who plays who:
    - 1-seed vs 16-seed (biggest mismatch)
    - 2-seed vs 15-seed
    - ... down to 8-seed vs 9-seed (most even matchup)

  This file's job is simply to fetch which 64 teams are in the tournament
  and what their seeds/regions are. That structure drives all the predictions.

WHY ESPN'S UNOFFICIAL API?
  ESPN doesn't publish a public API with official documentation, but their
  website loads bracket data via internal API endpoints. We discovered these
  endpoints by inspecting the network traffic in a browser's Developer Tools.

  This is a common technique for getting structured data from websites that
  don't offer a formal API. It's somewhat fragile — ESPN can change their
  endpoints at any time — so we include a complete manual fallback.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import requests

ROOT = Path(__file__).parent.parent
OUT  = ROOT / "data" / "raw" / "bracket.json"

# Browser headers to avoid being identified as a bot
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
    "Accept": "application/json",
}

# ESPN's internal API endpoints for tournament bracket data.
# We try both — the first is the standard format, second is a year-specific URL.
ESPN_BRACKET_URLS = [
    "https://site.api.espn.com/apis/v2/sports/basketball/mens-college-basketball/tournaments/22",
    "https://site.api.espn.com/apis/v2/sports/basketball/mens-college-basketball/tournaments/2026",
]

# Alternative ESPN endpoint: the tournament scoreboard contains team/seed info
ESPN_BRACKET_SCOREBOARD = (
    "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/"
    "scoreboard?groups=100&dates=20260316-20260407&limit=100"
)

REGIONS = ["East", "West", "South", "Midwest"]

# ── MANUAL 2026 BRACKET FALLBACK ──────────────────────────────────────────────
# This is the authoritative hardcoded bracket from Selection Sunday 2026.
# Used when the ESPN API is unavailable or returns unexpected data.
#
# Each team entry has:
#   seed: the team's ranking in their region (1=best, 16=worst)
#   team: the team's name (must match names in team_stats.json for fuzzy matching)
#   id:   ESPN's internal team ID (used to fetch team-specific data if needed)
#
# "First Four" teams (marked in comments): these are the 4 games played before
# the main bracket begins, where seeds 11 and 16 play a preliminary game to
# determine who advances to the Round of 64.
MANUAL_BRACKET = {
    # 2026 NCAA Tournament — confirmed Selection Sunday March 15, 2026
    "East": [
        {"seed": 1,  "team": "Duke",              "id": "150"},
        {"seed": 2,  "team": "Connecticut",       "id": "41"},
        {"seed": 3,  "team": "Michigan State",    "id": "127"},
        {"seed": 4,  "team": "Kansas",            "id": "2305"},
        {"seed": 5,  "team": "St. John's",        "id": "2599"},
        {"seed": 6,  "team": "Louisville",        "id": "97"},
        {"seed": 7,  "team": "UCLA",              "id": "26"},
        {"seed": 8,  "team": "Ohio State",        "id": "194"},
        {"seed": 9,  "team": "TCU",               "id": "2628"},
        {"seed": 10, "team": "Central Florida",   "id": "2116"},
        {"seed": 11, "team": "South Florida",     "id": "58"},
        {"seed": 12, "team": "Northern Iowa",     "id": "2934"},
        {"seed": 13, "team": "Cal Baptist",       "id": "2856"},
        {"seed": 14, "team": "North Dakota State","id": "2449"},
        {"seed": 15, "team": "Furman",            "id": "231"},
        {"seed": 16, "team": "Siena",             "id": "2561"},
    ],
    "West": [
        {"seed": 1,  "team": "Arizona",           "id": "12"},
        {"seed": 2,  "team": "Purdue",            "id": "2509"},
        {"seed": 3,  "team": "Gonzaga",           "id": "2250"},
        {"seed": 4,  "team": "Arkansas",          "id": "8"},
        {"seed": 5,  "team": "Wisconsin",         "id": "275"},
        {"seed": 6,  "team": "BYU",               "id": "252"},
        {"seed": 7,  "team": "Miami (FL)",        "id": "2390"},
        {"seed": 8,  "team": "Villanova",         "id": "222"},
        {"seed": 9,  "team": "Utah State",        "id": "328"},
        {"seed": 10, "team": "Missouri",          "id": "142"},
        {"seed": 11, "team": "Texas/NC State",    "id": "251"},   # First Four game winner
        {"seed": 12, "team": "High Point",        "id": "2272"},
        {"seed": 13, "team": "Hawaii",            "id": "62"},
        {"seed": 14, "team": "Kennesaw State",    "id": "2503"},
        {"seed": 15, "team": "Queens",            "id": "2876"},
        {"seed": 16, "team": "Long Island",       "id": "2364"},
    ],
    "Midwest": [
        {"seed": 1,  "team": "Michigan",          "id": "130"},
        {"seed": 2,  "team": "Iowa State",        "id": "66"},
        {"seed": 3,  "team": "Virginia",          "id": "258"},
        {"seed": 4,  "team": "Alabama",           "id": "333"},
        {"seed": 5,  "team": "Texas Tech",        "id": "2641"},
        {"seed": 6,  "team": "Tennessee",         "id": "2633"},
        {"seed": 7,  "team": "Kentucky",          "id": "96"},
        {"seed": 8,  "team": "Georgia",           "id": "61"},
        {"seed": 9,  "team": "Saint Louis",       "id": "219"},
        {"seed": 10, "team": "Santa Clara",       "id": "2482"},
        {"seed": 11, "team": "Miami (OH)/SMU",    "id": "193"},   # First Four game winner
        {"seed": 12, "team": "Akron",             "id": "2"},
        {"seed": 13, "team": "Hofstra",           "id": "2258"},
        {"seed": 14, "team": "Wright State",      "id": "2711"},
        {"seed": 15, "team": "Tennessee State",   "id": "2634"},
        {"seed": 16, "team": "UMBC/Howard",       "id": "2378"},  # First Four game winner
    ],
    "South": [
        {"seed": 1,  "team": "Florida",           "id": "57"},
        {"seed": 2,  "team": "Houston",           "id": "248"},
        {"seed": 3,  "team": "Illinois",          "id": "356"},
        {"seed": 4,  "team": "Nebraska",          "id": "158"},
        {"seed": 5,  "team": "Vanderbilt",        "id": "238"},
        {"seed": 6,  "team": "North Carolina",    "id": "153"},
        {"seed": 7,  "team": "Saint Mary's",      "id": "2608"},
        {"seed": 8,  "team": "Clemson",           "id": "228"},
        {"seed": 9,  "team": "Iowa",              "id": "2294"},
        {"seed": 10, "team": "Texas A&M",         "id": "245"},
        {"seed": 11, "team": "VCU",               "id": "2670"},
        {"seed": 12, "team": "McNeese State",     "id": "2393"},
        {"seed": 13, "team": "Troy",              "id": "2653"},
        {"seed": 14, "team": "Penn",              "id": "183"},
        {"seed": 15, "team": "Idaho",             "id": "70"},
        {"seed": 16, "team": "Pra. View/Lehigh",  "id": "2480"},  # First Four game winner
    ],
}

# The 8 first-round seed matchups in every region.
# These pairs are set by the tournament structure (not by performance):
#   1 vs 16 (biggest mismatch), 2 vs 15, ..., 8 vs 9 (most even)
SEED_MATCHUPS = [(1, 16), (8, 9), (5, 12), (4, 13), (6, 11), (3, 14), (7, 10), (2, 15)]


def build_first_round(region_teams: list[dict]) -> list[dict]:
    """
    Generate the list of first-round games for one region.

    Takes the 16 teams (with their seeds) and creates the 8 scheduled games
    based on the standard seeding matchup structure.

    Example output for one game:
      {"team_a": "Duke", "seed_a": 1, "team_b": "Siena", "seed_b": 16}
    """
    by_seed = {t["seed"]: t for t in region_teams}
    games = []
    for s1, s2 in SEED_MATCHUPS:
        if s1 in by_seed and s2 in by_seed:
            games.append({
                "team_a": by_seed[s1]["team"],   # higher seed (better team)
                "seed_a": s1,
                "team_b": by_seed[s2]["team"],   # lower seed (underdog)
                "seed_b": s2,
            })
    return games


def fetch_espn_bracket() -> dict | None:
    """
    Try to fetch live bracket data from ESPN's internal API.

    ESPN's API returns nested JSON with regions and seeds. We parse it
    into the same format as MANUAL_BRACKET so the rest of the code
    doesn't need to care which source was used.

    Returns the regions dict if successful, None if the API is unavailable
    or returns unexpected data.
    """
    for url in ESPN_BRACKET_URLS:
        try:
            r = requests.get(url, headers=HEADERS, timeout=10)
            if r.status_code == 200:
                data = r.json()
                regions = {}

                # ESPN's bracket data can be nested in different ways
                # We try "bracket", "brackets", or the root object itself
                brackets = data.get("bracket", data.get("brackets", [data]))
                if isinstance(brackets, dict):
                    brackets = [brackets]

                for b in (brackets if isinstance(brackets, list) else []):
                    for region_key in ["regions", "groups"]:
                        for reg in b.get(region_key, []):
                            name = reg.get("name", reg.get("abbreviation", ""))
                            teams = []
                            for seed_entry in reg.get("seeds", reg.get("teams", [])):
                                seed = seed_entry.get("seed", seed_entry.get("seedNumber", 0))
                                # Team info can be nested in different structures
                                team_info = seed_entry.get("teams", [seed_entry])
                                if isinstance(team_info, list) and team_info:
                                    team_info = team_info[0]
                                team_name = (
                                    team_info.get("displayName") or
                                    team_info.get("shortDisplayName") or
                                    team_info.get("name", "")
                                )
                                team_id = str(team_info.get("id", ""))
                                if team_name:
                                    teams.append({"seed": int(seed), "team": team_name, "id": team_id})
                            if name and teams:
                                regions[name] = sorted(teams, key=lambda x: x["seed"])

                # Only return if we successfully got all 4 regions
                if len(regions) == 4:
                    return regions
        except Exception:
            pass   # silently fail and try the next URL
        time.sleep(0.5)   # brief pause between API attempts
    return None   # all attempts failed


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)

    print("Fetching 2026 NCAA bracket from ESPN...")
    regions = fetch_espn_bracket()

    if regions:
        print(f"  ESPN API returned {sum(len(v) for v in regions.values())} teams across {len(regions)} regions")
    else:
        # Fall back to the manually curated bracket
        print("  ESPN API unavailable — using curated 2026 bracket data")
        regions = MANUAL_BRACKET

    # Generate the first-round matchup schedule for each region
    first_round = {}
    for region, teams in regions.items():
        first_round[region] = build_first_round(teams)

    # Assemble the final bracket JSON
    bracket = {
        "year":         2026,
        "regions":      regions,       # all 64 teams organized by region and seed
        "first_round":  first_round,   # the 32 scheduled first-round games
        "total_teams":  sum(len(v) for v in regions.values()),
    }

    # Validation: print each region's seed range and team count
    for region, teams in regions.items():
        seeds = sorted(t["seed"] for t in teams)
        print(f"  {region}: {len(teams)} teams, seeds {seeds[0]}-{seeds[-1]}")

    total = bracket["total_teams"]
    if total not in (64, 68):
        # 68 is valid if First Four teams are counted separately
        print(f"  WARNING: Expected 64-68 teams, got {total}")

    OUT.write_text(json.dumps(bracket, indent=2))
    print(f"\n✓ Bracket saved → {OUT}")
    print(f"  Total teams: {total}")


if __name__ == "__main__":
    main()
