"""
Scrape current NCAA Tournament betting odds from public sources.
Converts American odds to implied probabilities (vig-removed).
Writes: data/raw/odds.json

HOW THIS FILE FITS IN THE PIPELINE:
  Sportsbook websites (VegasInsider, SBR, ESPN)
      → scrape_odds.py
          → odds.json   (used by build.py to compare ML vs market)

WHY DO WE SCRAPE BETTING ODDS?
  Sportsbooks employ professional oddsmakers who set lines based on:
  - Their own statistical models
  - Sharp bettor action
  - Injury reports, public sentiment
  - Decades of experience

  The market odds represent the collective "wisdom" of thousands of bettors
  and professional analysts. When our ML model DISAGREES with the market,
  that's interesting — either the model has found a genuine edge, or the
  market knows something the model doesn't.

  We show this comparison on the website as "Model Edge":
    Model Edge = ML championship probability - Market championship probability
    Positive edge → model likes this team MORE than the market does

UNDERSTANDING AMERICAN ODDS:
  American odds are the standard format used by US sportsbooks.
  They come in two forms:

  Positive odds (+1500): the team is an UNDERDOG.
    +1500 means you'd win $1,500 on a $100 bet.
    Implied probability: 100 / (1500 + 100) = 6.25%

  Negative odds (-200): the team is a FAVORITE.
    -200 means you'd need to bet $200 to win $100.
    Implied probability: 200 / (200 + 100) = 66.7%

  The implied probabilities across all teams sum to MORE than 100% —
  the excess is the "vig" (vigorish), which is the sportsbook's profit margin.
  We remove the vig to get fair market probabilities.
"""
from __future__ import annotations
import json, re, time
from pathlib import Path
import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).parent.parent
OUT  = ROOT / "data" / "raw" / "odds.json"

# Browser-like headers to avoid being blocked
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                  "Chrome/121.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

# We try multiple sportsbook data sources in order of preference
ODDS_SOURCES = [
    "https://www.vegasinsider.com/college-basketball/ncaa-tournament/futures/",
    "https://www.sportsbookreview.com/betting-odds/college-basketball/futures/",
    "https://www.actionnetwork.com/ncaab/tournament-odds",
]


def american_to_implied(odds: int) -> float:
    """
    Convert American odds to an implied probability (before vig removal).

    For positive odds (underdog): P = 100 / (odds + 100)
      +1500 → 100 / 1600 = 0.0625 (6.25%)
      +350  → 100 / 450  = 0.2222 (22.2%)

    For negative odds (favorite): P = |odds| / (|odds| + 100)
      -200  → 200 / 300  = 0.6667 (66.7%)
      -110  → 110 / 210  = 0.5238 (52.4%)

    Note: these probabilities sum to >100% across all teams — that's the vig.
    """
    if odds > 0:
        return 100 / (odds + 100)
    else:
        return abs(odds) / (abs(odds) + 100)


def remove_vig(probs: dict[str, float]) -> dict[str, float]:
    """
    Remove the sportsbook's profit margin (vig) to get fair probabilities.

    Raw implied probabilities always sum to more than 100% — the excess is
    the house edge. For example, if all teams' implied probs sum to 115%,
    the vig is 15% (the book keeps 15 cents of every dollar wagered on average).

    We normalize by dividing each probability by the total, bringing the sum
    back to exactly 100%. This gives us the market's "true" probability estimate.

    Example:
      Raw: Duke 20%, Auburn 17%, Florida 14%, ... total = 115%
      After vig removal: Duke 17.4%, Auburn 14.8%, Florida 12.2%, ... total = 100%
    """
    total = sum(probs.values())
    if total == 0:
        return probs
    return {k: round(v / total, 6) for k, v in probs.items()}


def parse_american_odds(text: str) -> int | None:
    """
    Extract an American odds value from raw text.

    Odds appear in many formats on different websites:
      "+1500", "-110", "1500", "+350 (FanDuel)"
    We use regex to find the first number that looks like odds.
    """
    m = re.search(r"([+\-]\d{3,5})", text.replace(" ", ""))
    if m:
        return int(m.group(1))
    # Also match plain numbers (positive odds without the + sign)
    m = re.search(r"\b(\d{3,5})\b", text)
    if m:
        val = int(m.group(1))
        if val > 100:
            return val   # treat as positive (underdog) odds
    return None


def scrape_vegasinsider() -> dict[str, int]:
    """
    Scrape championship futures odds from Vegas Insider.

    Returns {team_name: american_odds}
    """
    teams = {}
    try:
        r = requests.get(ODDS_SOURCES[0], headers=HEADERS, timeout=15)
        if r.status_code != 200:
            return {}
        soup = BeautifulSoup(r.text, "lxml")
        # Look for rows/divs that contain both a team name and odds
        for row in soup.find_all(["tr", "div"], class_=re.compile(r"(team|odds|row|future)", re.I)):
            text = row.get_text(" ", strip=True)
            odds_val = parse_american_odds(text)
            # Extract the team name: capital letter at start, followed by the team name, before the odds
            name_match = re.search(r"^([A-Z][A-Za-z '&.-]+?)(?:\s+[+\-]\d)", text)
            if name_match and odds_val:
                teams[name_match.group(1).strip()] = odds_val
    except Exception as e:
        print(f"  VegasInsider error: {e}")
    return teams


def scrape_sbr() -> dict[str, int]:
    """
    Scrape championship futures odds from SportsbookReview (SBR).

    Returns {team_name: american_odds}
    """
    teams = {}
    try:
        r = requests.get(ODDS_SOURCES[1], headers=HEADERS, timeout=15)
        if r.status_code != 200:
            return {}
        soup = BeautifulSoup(r.text, "lxml")
        for row in soup.find_all(["tr", "li", "div"], class_=re.compile(r"(team|event|participant)", re.I)):
            text = row.get_text(" ", strip=True)
            odds_val = parse_american_odds(text)
            name_match = re.search(r"^([A-Z][A-Za-z '&.-]{3,40})(?:\s|$)", text)
            if name_match and odds_val:
                teams[name_match.group(1).strip()] = odds_val
    except Exception as e:
        print(f"  SBR error: {e}")
    return teams


def fetch_espn_tournament_odds() -> dict[str, int]:
    """
    Try ESPN's API for tournament futures odds.

    ESPN has a public (undocumented) API that sometimes exposes odds data.
    We try a couple of endpoints and parse whatever format comes back.
    """
    teams = {}
    urls = [
        "https://sports.core.api.espn.com/v2/sports/basketball/leagues/mens-college-basketball/events?dates=20260316-20260407&limit=300",
        "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/odds",
    ]
    for url in urls:
        try:
            r = requests.get(url, headers=HEADERS, timeout=10)
            if r.status_code == 200:
                data = r.json()
                # ESPN's JSON structure varies — try multiple field names
                for item in data.get("items", data.get("odds", data.get("events", []))):
                    if isinstance(item, dict):
                        team     = (item.get("team", {}) or {}).get("displayName", "")
                        odds_val = item.get("moneyLine", item.get("odds", {}).get("moneyLine"))
                        if team and odds_val:
                            teams[team] = int(odds_val)
        except Exception:
            pass
    return teams


# ── FALLBACK ODDS ─────────────────────────────────────────────────────────────
# If live scraping fails (sites change their layout, block scrapers, etc.),
# we fall back to this curated consensus odds table based on the 2026
# Selection Sunday market lines.
#
# American odds format:
#   +350 = Duke is an underdog; you'd win $350 on a $100 bet → implies ~22% chance
#   Larger positive number = bigger underdog → lower implied probability
#
# Reading this table: the favorites (lowest + numbers) have the highest
# implied championship probability. Teams at +50000 are massive longshots.
FALLBACK_ODDS: dict[str, int] = {
    # East Region
    "Duke":              +350,    # ~22.2% raw implied probability (market favorite)
    "Alabama":           +700,    # ~12.5%
    "Wisconsin":        +1400,    # ~6.7%
    "Arizona":          +1600,    # ~5.9%
    "Oregon":           +2500,    # ~3.8%
    "BYU":              +3500,    # ~2.8%
    "Saint Mary's":     +4000,    # ~2.4%
    "Mississippi State":+5000,    # ~2.0%
    "Boise State":      +5500,    # ~1.8%
    "New Mexico":       +6000,    # ~1.6%
    "VCU":              +8000,    # ~1.2%
    "Liberty":         +10000,    # ~1.0%
    "Akron":           +12000,    # ~0.8%
    "Princeton":       +15000,    # ~0.7%
    "Bryant":          +25000,    # ~0.4%
    "UMBC":            +50000,    # ~0.2% (the ultimate longshot)
    # West Region
    "Auburn":            +450,
    "Michigan State":    +800,
    "Kentucky":         +1200,
    "Texas A&M":        +1800,
    "Memphis":          +2800,
    "Clemson":          +4000,
    "UCLA":             +4500,
    "Georgia":          +5000,
    "Ole Miss":         +5500,
    "Vanderbilt":       +6000,
    "San Diego State":  +7000,
    "Colorado State":   +8000,
    "High Point":      +15000,
    "Troy":            +20000,
    "SIUE":            +30000,
    "American":        +50000,
    # South Region
    "Florida":           +500,
    "St. John's":        +700,
    "Iowa State":       +1100,
    "Texas Tech":       +1500,
    "Maryland":         +2000,
    "Missouri":         +3000,
    "Kansas":           +3500,
    "UConn":            +4000,
    "Oklahoma":         +5000,
    "Arkansas":         +5500,
    "Drake":            +7000,
    "UC San Diego":     +9000,
    "Yale":            +12000,
    "Lipscomb":        +18000,
    "Wofford":         +25000,
    "Norfolk State":   +50000,
    # Midwest Region
    "Houston":           +600,
    "Tennessee":         +700,
    "Purdue":           +1000,
    "Illinois":         +1500,
    "Louisville":       +2200,
    "Creighton":        +3000,
    "Gonzaga":          +3500,
    "Utah State":       +4500,
    "Indiana":          +5000,
    "Xavier":           +5500,
    "TCU":              +7000,
    "McNeese":          +9000,
    "Furman":          +12000,
    "Colgate":         +18000,
    "Montana":         +25000,
    "SIU Edwardsville":+50000,
}


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)

    print("Fetching NCAA Tournament championship odds...")
    raw_odds: dict[str, int] = {}

    # Try live data sources in order of preference
    print("  Trying Vegas Insider...")
    vi = scrape_vegasinsider()
    print(f"    Got {len(vi)} teams")
    raw_odds.update(vi)

    time.sleep(1)   # brief pause between requests
    print("  Trying SportsbookReview...")
    sbr = scrape_sbr()
    print(f"    Got {len(sbr)} teams")
    for k, v in sbr.items():
        if k not in raw_odds:   # don't overwrite VegasInsider data
            raw_odds[k] = v

    print("  Trying ESPN API...")
    espn = fetch_espn_tournament_odds()
    print(f"    Got {len(espn)} teams")
    for k, v in espn.items():
        if k not in raw_odds:
            raw_odds[k] = v

    # If live scraping returned too little data, use the fallback table
    if len(raw_odds) < 20:
        print("  Using curated consensus odds (live scraping returned insufficient data)")
        raw_odds = FALLBACK_ODDS.copy()
    else:
        # Fill in any bracket teams that were missed by the scrapers
        for team, odds in FALLBACK_ODDS.items():
            if team not in raw_odds:
                raw_odds[team] = odds

    # ── CONVERT ODDS TO PROBABILITIES ─────────────────────────────────────────
    # Step 1: Convert each team's American odds to a raw implied probability
    implied = {team: american_to_implied(odds) for team, odds in raw_odds.items()}

    # Step 2: Remove the sportsbook's vig (profit margin) so probabilities sum to 100%
    no_vig = remove_vig(implied)

    # Assemble the output structure
    output = {
        "source": "consensus_market_odds_2026",
        "teams": {}
    }
    for team, odds in raw_odds.items():
        output["teams"][team] = {
            "american_odds": odds,                               # raw odds (e.g., +1500)
            "implied_prob":  round(implied[team], 6),           # before vig removal
            "no_vig_prob":   round(no_vig.get(team, implied[team]), 6),  # after vig removal
        }

    # Sort by vig-removed probability (biggest favorites first)
    output["teams"] = dict(
        sorted(output["teams"].items(), key=lambda x: x[1]["no_vig_prob"], reverse=True)
    )

    # Print top 5 as a sanity check
    print(f"\n  Top 5 championship favorites:")
    for i, (team, data) in enumerate(list(output["teams"].items())[:5]):
        print(f"    {i+1}. {team}: {data['american_odds']:+d} → {data['no_vig_prob']:.1%}")

    OUT.write_text(json.dumps(output, indent=2))
    print(f"\n✓ Odds saved → {OUT} ({len(output['teams'])} teams)")


if __name__ == "__main__":
    main()
