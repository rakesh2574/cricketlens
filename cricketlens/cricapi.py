"""
CricketLens — live cricket data via cricketdata.org (cricapi.com).

Turns the real API's flat career-stat rows into our PlayerStats model. The free
tier allows ~100 hits/day, so every search and player_info response is cached to
a local JSON file — repeat runs for the same player cost zero hits.

Reality check (verified by probing the API):
  - The API exposes CAREER AGGREGATES per matchtype (m, runs, avg, sr), NOT
    recent-innings scores. So PlayerStats.last5_scores is None for live data,
    and compute_form_score falls back to an avg/strike-rate-based form index.
  - "t20" maps to the international "t20i" matchtype (plain "t20" rows are empty
    for most international players).
"""

from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Optional

from .models import (
    BatterLine,
    BowlerLine,
    InningsSummary,
    MatchSummary,
    PlayerStats,
)

API = "https://api.cricapi.com/v1"

# Known IPL season -> series id (from the API; stable). Saves a search hit.
IPL_SERIES: dict[int, str] = {
    2027: "df59249a-2576-4995-8d14-44be98052067",
    2026: "87c62aac-bc3c-4738-ab93-19da0690488f",
    2025: "d5a498c8-7596-4b93-8ab0-e0efc3345312",
    2024: "76ae85e2-88e5-4e99-83e4-5f352108aebc",
    2023: "c75f8952-74d4-416f-b7b4-7da4b4e3ae6e",
    2022: "47b54677-34de-4378-9019-154e82b9cc1a",
}

# Common short names / franchises -> canonical IPL team name fragments.
TEAM_ALIASES: dict[str, str] = {
    "csk": "chennai", "chennai": "chennai", "chennai super kings": "chennai",
    "mi": "mumbai", "mumbai": "mumbai", "mumbai indians": "mumbai",
    "rcb": "bengaluru", "bangalore": "bengaluru", "bengaluru": "bengaluru",
    "royal challengers": "bengaluru",
    "kkr": "kolkata", "kolkata": "kolkata", "kolkata knight riders": "kolkata",
    "gt": "gujarat", "gujarat": "gujarat", "gujarat titans": "gujarat",
    "lsg": "lucknow", "lucknow": "lucknow", "lucknow super giants": "lucknow",
    "dc": "delhi", "delhi": "delhi", "delhi capitals": "delhi",
    "srh": "hyderabad", "hyderabad": "hyderabad", "sunrisers": "hyderabad",
    "pbks": "punjab", "punjab": "punjab", "punjab kings": "punjab",
    "rr": "rajasthan", "rajasthan": "rajasthan", "rajasthan royals": "rajasthan",
}
_CACHE_PATH = Path(__file__).resolve().parent.parent / ".cricapi_cache.json"

# our format -> cricapi matchtype candidates, in priority order
_FMT_MAP: dict[str, list[str]] = {
    "odi": ["odi"],
    "t20": ["t20i", "t20"],
    "test": ["test"],
}


class CricApiError(Exception):
    """Transient API problem (network, rate limit, bad response)."""


class CricApiNotFound(Exception):
    """Player or requested format genuinely not available."""


# ----------------------------- tiny disk cache ----------------------------- #
def _load_cache() -> dict[str, Any]:
    if _CACHE_PATH.exists():
        try:
            return json.loads(_CACHE_PATH.read_text())
        except Exception:
            return {}
    return {}


def _save_cache(cache: dict[str, Any]) -> None:
    try:
        _CACHE_PATH.write_text(json.dumps(cache))
    except Exception:
        pass  # cache is best-effort; never fail a run because of it


def _get_json(url: str) -> dict[str, Any]:
    try:
        with urllib.request.urlopen(url, timeout=20) as r:
            data = json.load(r)
    except Exception as e:  # network, timeout, JSON error
        raise CricApiError(f"request failed: {e}") from e
    if data.get("status") != "success":
        raise CricApiError(f"API status={data.get('status')}: {data.get('info')}")
    return data


# ------------------------------- API calls --------------------------------- #
def _search_player_id(name: str, cache: dict[str, Any]) -> str:
    key = os.environ["CRICAPI_KEY"]
    ck = f"search::{name.lower().strip()}"
    if ck in cache:
        return cache[ck]
    q = urllib.parse.quote(name)
    data = _get_json(f"{API}/players?apikey={key}&offset=0&search={q}")
    results = data.get("data") or []
    if not results:
        raise CricApiNotFound(f"no player matches {name!r}")
    # prefer an exact (case-insensitive) name match, else the first result
    exact = [p for p in results if p["name"].lower() == name.lower().strip()]
    pid = (exact[0] if exact else results[0])["id"]
    cache[ck] = pid
    _save_cache(cache)
    return pid


def _player_info(pid: str, cache: dict[str, Any]) -> dict[str, Any]:
    key = os.environ["CRICAPI_KEY"]
    ck = f"info::{pid}"
    if ck in cache:
        return cache[ck]
    data = _get_json(f"{API}/players_info?apikey={key}&id={pid}")
    info = data.get("data") or {}
    cache[ck] = info
    _save_cache(cache)
    return info


def _batting_row(info: dict[str, Any], fmt: str) -> Optional[dict[str, str]]:
    """Collapse the flat stat rows into {stat: value} for the best matchtype."""
    rows = info.get("stats") or []
    for mt in _FMT_MAP[fmt]:
        bat = {r["stat"]: r["value"] for r in rows
               if r.get("fn") == "batting" and r.get("matchtype") == mt}
        if bat.get("runs") not in (None, "", "0") and bat.get("avg") not in (None, ""):
            return bat
    return None


def _to_float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _to_int(v: Any, default: int = 0) -> int:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return default


def get_real_player_stats(name: str, fmt: str) -> PlayerStats:
    """Fetch real career batting stats for `name` in `fmt`. Synchronous (urllib);
    callers run it via asyncio.to_thread. Raises CricApiNotFound / CricApiError."""
    fmt = fmt.lower()
    if fmt not in _FMT_MAP:
        raise CricApiNotFound(f"unsupported format {fmt!r}")
    cache = _load_cache()
    pid = _search_player_id(name, cache)
    info = _player_info(pid, cache)
    bat = _batting_row(info, fmt)
    if bat is None:
        raise CricApiNotFound(f"no {fmt} batting stats for {info.get('name', name)}")

    matches = max(1, _to_int(bat.get("m")))
    return PlayerStats(
        name=info.get("name", name),
        team=info.get("country", "Unknown"),
        role=info.get("role") or info.get("battingStyle") or "Batter",
        fmt=fmt,  # type: ignore[arg-type]
        matches=min(matches, 1000),
        runs=min(_to_int(bat.get("runs")), 60000),
        average=min(_to_float(bat.get("avg")), 200.0),
        strike_rate=min(_to_float(bat.get("sr")), 400.0),
        last5_scores=None,            # career aggregates only — honest about it
        source="cricapi",
    )


# ===================== MATCH ANALYSIS (turning points) ===================== #
def _team_key(name: str) -> str:
    return TEAM_ALIASES.get(name.lower().strip(), name.lower().strip())


def _series_matches(series_id: str, cache: dict[str, Any]) -> list[dict[str, Any]]:
    key = os.environ["CRICAPI_KEY"]
    ck = f"series::{series_id}"
    if ck in cache:
        return cache[ck]
    data = _get_json(f"{API}/series_info?apikey={key}&id={series_id}")
    matches = (data.get("data") or {}).get("matchList") or []
    cache[ck] = matches
    _save_cache(cache)
    return matches


def find_ipl_match(team1: str, team2: str, season: Optional[int] = None) -> dict[str, str]:
    """Find the most recent IPL match between two teams. Returns
    {match_id, name, date}. Searches recent seasons if none given."""
    cache = _load_cache()
    k1, k2 = _team_key(team1), _team_key(team2)
    seasons = [season] if season else [2026, 2025, 2024, 2023, 2022]
    best: Optional[dict[str, Any]] = None
    for yr in seasons:
        sid = IPL_SERIES.get(yr)
        if not sid:
            continue
        for m in _series_matches(sid, cache):
            if not m.get("matchEnded"):
                continue
            teams = " | ".join(m.get("teams", [])).lower()
            if k1 in teams and k2 in teams:
                # keep the latest by dateTimeGMT
                if best is None or (m.get("dateTimeGMT", "") > best.get("dateTimeGMT", "")):
                    best = m
        if best is not None:
            break  # found in the most recent season we checked
    if best is None:
        raise CricApiNotFound(
            f"no completed IPL match found between {team1!r} and {team2!r}")
    return {"match_id": best["id"], "name": best["name"],
            "date": best.get("dateTimeGMT", "")}


def _innings_summary(inn: dict[str, Any]) -> InningsSummary:
    import re
    bat_rows = inn.get("batting") or []
    bowl_rows = inn.get("bowling") or []
    extras = inn.get("extras") or {}
    # team name lives on inning string like "Team Name Inning 1"
    team = re.sub(r"\s*Inning(s)?\s*\d*\s*$", "", inn.get("inning") or "").strip()

    # `totals` is often empty in the API, so derive from the rows.
    def _is_out(b: dict) -> bool:
        txt = (b.get("dismissal-text") or "").strip().lower()
        return bool(txt) and "not out" not in txt
    runs = sum(_to_int(b.get("r")) for b in bat_rows) + _to_int(extras.get("r"))
    wickets = sum(1 for b in bat_rows if _is_out(b))
    overs = round(sum(_to_float(bw.get("o")) for bw in bowl_rows), 1)

    batters = sorted(
        ({"name": (b.get("batsman") or {}).get("name", "?"),
          "runs": _to_int(b.get("r")), "balls": _to_int(b.get("b")),
          "fours": _to_int(b.get("4s")), "sixes": _to_int(b.get("6s")),
          "out": bool(b.get("dismissal-text"))}
         for b in bat_rows),
        key=lambda x: x["runs"], reverse=True)[:3]
    bowlers = sorted(
        ({"name": (bw.get("bowler") or {}).get("name", "?"),
          "overs": _to_float(bw.get("o")), "runs": _to_int(bw.get("r")),
          "wickets": _to_int(bw.get("w")), "economy": _to_float(bw.get("eco"))}
         for bw in bowl_rows),
        key=lambda x: (x["wickets"], -x["runs"]), reverse=True)[:3]

    return InningsSummary(
        team=team or "Unknown",
        runs=runs,
        wickets=min(wickets, 10),
        overs=overs,
        top_batters=[BatterLine(**b) for b in batters],
        top_bowlers=[BowlerLine(**b) for b in bowlers],
    )


def get_match_summary(match_id: str) -> MatchSummary:
    """Fetch a scorecard and compress it to an LLM-sized MatchSummary."""
    cache = _load_cache()
    ck = f"scorecard::{match_id}"
    if ck in cache:
        raw = cache[ck]
    else:
        key = os.environ["CRICAPI_KEY"]
        raw = _get_json(f"{API}/match_scorecard?apikey={key}&id={match_id}").get("data") or {}
        cache[ck] = raw
        _save_cache(cache)
    innings = [_innings_summary(i) for i in (raw.get("scorecard") or [])]
    return MatchSummary(
        match_id=match_id,
        name=raw.get("name", ""),
        venue=raw.get("venue", ""),
        date=raw.get("dateTimeGMT", ""),
        toss_winner=raw.get("tossWinner", ""),
        toss_choice=raw.get("tossChoice", ""),
        winner=raw.get("matchWinner", ""),
        result=raw.get("status", ""),
        innings=innings,
    )
