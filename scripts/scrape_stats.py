"""
Scrape 2025-26 NCAA men's basketball team stats from sports-reference.com.
Writes: data/raw/team_stats.json

HOW THIS FILE FITS IN THE PIPELINE:
  sports-reference.com (or ESPN API)
      → scrape_stats.py
          → team_stats.json   (used by feature_engineering.py)

WHAT IS WEB SCRAPING?
  Web scraping is the automated extraction of data from websites.
  Instead of a human manually copying stats from a table on a website,
  we write code to:
    1. Download the webpage's HTML (the raw text that browsers render)
    2. Parse the HTML to find the data tables
    3. Extract the numbers we care about
    4. Save them in a structured format (JSON)

  This is how most ML projects get their training data when no official
  API exists. It's common, legal when done respectfully (not overloading
  servers), and essential for staying up-to-date with current season stats.

WHY sports-reference.com?
  It's the most comprehensive free source of college basketball statistics.
  It has every team's full season stats going back decades.
"""
from __future__ import annotations
import json, re, time
from pathlib import Path
import requests        # HTTP library for making web requests
from bs4 import BeautifulSoup   # HTML parser ("Beautiful Soup" because it parses messy HTML)

ROOT = Path(__file__).parent.parent
OUT  = ROOT / "data" / "raw" / "team_stats.json"

# Browser-like headers to avoid being blocked by the website.
# Some sites reject requests that don't look like they're coming from a real browser.
# We mimic Chrome's request headers so the server thinks we're a normal visitor.
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                  "Chrome/120.0.0.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
}

# Two pages from sports-reference.com:
#   BASE_URL = standard stats (wins, losses, points per game, shooting percentages)
#   ADV_URL  = advanced stats (adjusted efficiency, strength of schedule, pace)
BASE_URL = "https://www.sports-reference.com/cbb/seasons/men/2026-school-stats.html"
ADV_URL  = "https://www.sports-reference.com/cbb/seasons/men/2026-advanced-school-stats.html"

# ESPN public API as a fallback if sports-reference is unavailable
ESPN_STATS_URL = (
    "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/"
    "teams?groups=50&limit=500&stats=1"
)


def normalize_name(name: str) -> str:
    """
    Standardize team names for consistent matching across data sources.

    Different sources use slightly different naming conventions:
      "Michigan State University" vs "Michigan St." vs "Michigan State"

    We apply simple transformations to reduce these mismatches.
    (More sophisticated matching happens in feature_engineering.py via difflib.)
    """
    name = re.sub(r"\s*\(.*?\)", "", name).strip()   # remove parenthetical suffixes: "UCLA (CA)" → "UCLA"
    name = name.replace("State", "St.").replace("&", "and")
    return name.strip()


def parse_sportsref_table(html: str, table_id: str) -> dict[str, dict]:
    """
    Extract a data table from sports-reference HTML.

    Sports-reference HTML tables are identified by an HTML "id" attribute
    (e.g., id="basic_school_stats"). This function finds that specific table
    and extracts all rows into a dict keyed by team name.

    Note: sports-reference sometimes hides tables inside HTML comments to
    prevent easy scraping. We handle that by also searching inside comments.

    Returns: {team_name: {stat_name: raw_value_string}}
    """
    soup = BeautifulSoup(html, "lxml")   # parse the HTML into a tree structure
    table = soup.find("table", {"id": table_id})

    if not table:
        # Check if the table is hidden in HTML comments (sports-reference trick)
        # HTML comments look like: <!-- ... table content ... -->
        comments = soup.find_all(string=lambda text: isinstance(text, str) and table_id in text)
        for c in comments:
            sub = BeautifulSoup(c, "lxml")
            table = sub.find("table", {"id": table_id})
            if table:
                break

    if not table:
        return {}   # table not found

    teams = {}
    for row in table.find("tbody").find_all("tr"):
        # Skip header rows embedded in the table body (sports-reference does this)
        classes = row.get("class", [])
        if "thead" in classes or "over_header" in classes:
            continue

        cells = row.find_all(["th", "td"])
        if len(cells) < 5:
            continue   # skip rows with too few columns (likely dividers)

        # sports-reference uses "data-stat" attributes on each cell to identify the stat
        # e.g.: <td data-stat="pts_per_g">82.4</td>
        # We build a dict from these attributes: {"pts_per_g": "82.4", ...}
        row_data = {
            cell.get("data-stat", ""): cell.text.strip()
            for cell in cells
            if cell.get("data-stat") and cell.get("data-stat") not in ("DUMMY", "")
        }

        # The team name column is called "school_name" or "school" depending on the page
        school = row_data.get("school_name", row_data.get("school", "")).strip()
        if school and school not in ("School", ""):   # "School" is a header row artifact
            teams[school] = row_data

    return teams


def safe_float(val: str | None, default: float = 0.0) -> float:
    """
    Safely convert a string to a float, returning a default if conversion fails.

    Stats tables often have missing values represented as "", "—", or "-".
    Python's float() would crash on these, so we handle them gracefully.
    """
    try:
        return float(val) if val and val not in ("", "—", "-") else default
    except (ValueError, TypeError):
        return default


def safe_int(val: str | None, default: int = 0) -> int:
    """Same as safe_float but returns an integer."""
    try:
        return int(val) if val and val not in ("", "—", "-") else default
    except (ValueError, TypeError):
        return default


def fetch_sportsref() -> dict[str, dict]:
    """
    Download and parse both the basic and advanced stats tables from sports-reference.

    We scrape two pages:
    1. Basic stats: wins, losses, points per game, shooting percentages, rebounds, etc.
    2. Advanced stats: adjusted efficiency ratings, strength of schedule, pace, etc.

    We merge both into one dict per team, giving us a comprehensive stat profile.
    """
    teams: dict[str, dict] = {}
    for url, label in [(BASE_URL, "basic"), (ADV_URL, "advanced")]:
        try:
            time.sleep(2)   # wait 2 seconds between requests — be a polite scraper!
            r = requests.get(url, headers=HEADERS, timeout=15)
            if r.status_code != 200:
                print(f"  sports-reference {label} returned {r.status_code}")
                continue

            # Try the expected table ID first, then fall back to generic names
            table_id = "basic_school_stats" if label == "basic" else "adv_school_stats"
            raw = parse_sportsref_table(r.text, table_id)
            if not raw:
                for tid in ["school_stats", "stats", "per_game"]:
                    raw = parse_sportsref_table(r.text, tid)
                    if raw:
                        break

            print(f"  sports-reference {label}: {len(raw)} teams")

            # Merge this table's data into the overall teams dict
            for school, row in raw.items():
                if school not in teams:
                    teams[school] = {}
                teams[school].update(row)   # update merges new keys, preserves existing

        except Exception as e:
            print(f"  sports-reference {label} error: {e}")

    return teams


def build_team_stats(raw: dict[str, dict]) -> dict[str, dict]:
    """
    Transform raw scraped data into clean, consistently formatted team stats.

    Sports-reference gives us raw strings like "82.4" for a total or per-game value.
    This function:
    1. Converts strings to floats/ints
    2. Handles sports-reference's quirk of sometimes providing totals (need to divide by games)
       and sometimes per-game values (use directly)
    3. Standardizes all stat names

    The resulting dict has the same schema regardless of which page the data came from.
    """
    result = {}
    for name, row in raw.items():
        # Wins and losses (try multiple column name variants)
        wins   = safe_int(row.get("wins",   row.get("w", 0)))
        losses = safe_int(row.get("losses", row.get("l", 0)))
        games  = safe_int(row.get("g", wins + losses))
        if games == 0:
            games = wins + losses
        win_pct = wins / games if games > 0 else 0.0

        # Points per game: sports-reference sometimes gives season totals, sometimes per-game
        # If total is >> games count, it's a total (divide by games). Otherwise it's per-game.
        total_pts = safe_float(row.get("pts",     0))
        total_opp = safe_float(row.get("opp_pts", 0))
        ppg     = total_pts / games if games > 0 and total_pts > 0 else safe_float(row.get("pts_per_g", 0))
        opp_ppg = total_opp / games if games > 0 and total_opp > 0 else safe_float(row.get("opp_pts_per_g", 0))

        # Helper function: convert a stat to per-game if it looks like a season total
        # Heuristic: if the value > games, it's probably a total (e.g., 1200 total rebounds)
        # If value ≤ games, it's probably already per-game (e.g., 36.5 rebounds per game)
        def per_game(key: str, alt: str = "") -> float:
            v = safe_float(row.get(key, row.get(alt, 0)))
            return round(v / games, 1) if games > 0 and v > games else v

        result[name] = {
            "wins":     wins,
            "losses":   losses,
            "win_pct":  round(win_pct, 4),

            # Scoring
            "ppg":      round(ppg, 1),      # points per game (offense)
            "opp_ppg":  round(opp_ppg, 1),  # opponent points per game (defense)

            # Shooting percentages (expressed as decimals: 0.475 = 47.5%)
            "fg_pct":   safe_float(row.get("fg_pct",  row.get("fg%", 0))),      # field goal %
            "fg3_pct":  safe_float(row.get("fg3_pct", row.get("3p%", row.get("fg3%", 0)))),  # 3-point %
            "ft_pct":   safe_float(row.get("ft_pct",  row.get("ft%", 0))),      # free throw %

            # Rebounding (per game)
            "orb":   per_game("orb", "off_reb"),   # offensive rebounds
            "drb":   per_game("drb", "def_reb"),   # defensive rebounds
            "trb":   per_game("trb", "tot_reb"),   # total rebounds

            # Ball handling (per game)
            "ast":   per_game("ast", "assists"),   # assists
            "tov":   per_game("tov", "to"),        # turnovers (lower = better)
            "stl":   per_game("stl", "steals"),    # steals
            "blk":   per_game("blk", "blocks"),    # blocks

            # Advanced efficiency metrics (from KenPom-style ratings):
            # These rate a team's offense/defense per 100 possessions, adjusted for opponent strength
            # Higher adj_off = better offense. Lower adj_def = better defense.
            "adj_off":  safe_float(row.get("adj_off",  row.get("adjoe", row.get("off_rtg", 0)))),
            "adj_def":  safe_float(row.get("adj_def",  row.get("adjde", row.get("def_rtg", 0)))),

            # Strength of Schedule: how hard was a team's schedule?
            # Higher = played harder opponents. Important context for win-loss records.
            "sos":      safe_float(row.get("sos", row.get("strength_of_schedule", 0))),
            "sos_rank": safe_int(row.get("sos_rank",  row.get("ranker", 0))),

            # NET Ranking: the NCAA's official metric used for tournament seeding
            # Lower = better (similar to golf). Used by the selection committee.
            "net_rank": safe_int(row.get("net_rank", row.get("rk", 0))),

            # Pace: estimated number of possessions per 40 minutes
            # Higher pace teams play faster (more scoring opportunities per game)
            "pace":     safe_float(row.get("pace", 0)),
        }
    return result


def fetch_espn_fallback() -> dict[str, dict]:
    """
    Minimal fallback using ESPN's public API.

    If sports-reference scraping fails, we can at least get team names from ESPN.
    This won't have full stats but ensures we have a list of valid team names
    for fuzzy matching in feature_engineering.py.
    """
    teams = {}
    try:
        r = requests.get(ESPN_STATS_URL, headers=HEADERS, timeout=15)
        if r.status_code == 200:
            data = r.json()
            # Navigate ESPN's nested JSON structure to find team names
            for item in data.get("sports", [{}])[0].get("leagues", [{}])[0].get("teams", []):
                t = item.get("team", {})
                name = t.get("displayName", t.get("name", ""))
                if name:
                    teams[name] = {"_source": "espn_api"}   # mark as ESPN-sourced
    except Exception:
        pass   # silently fail — this is a fallback
    return teams


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)

    print("Fetching 2025-26 team stats from sports-reference.com...")
    raw = fetch_sportsref()

    # If we got fewer than 50 teams, scraping likely failed — use ESPN fallback
    if len(raw) < 50:
        print("  Falling back to ESPN API for team names...")
        raw.update(fetch_espn_fallback())

    stats = build_team_stats(raw)

    # Filter out empty rows and header rows that slipped through
    # (any "team" with 0 wins and 0 losses is not a real team)
    stats = {k: v for k, v in stats.items() if k and k != "School" and v["wins"] + v["losses"] > 0}

    print(f"  Total teams with stats: {len(stats)}")

    # Print a few sample teams to verify the data looks reasonable
    for name, s in list(stats.items())[:3]:
        print(f"  {name}: {s['wins']}-{s['losses']} ({s['win_pct']:.3f}), {s['ppg']} PPG")

    OUT.write_text(json.dumps(stats, indent=2))
    print(f"\n✓ Team stats saved → {OUT}")


if __name__ == "__main__":
    main()
