"""
CricketLens — local sample dataset.

We keep a small, embedded dataset so the agent runs end-to-end with NO external
API keys or network access. In a production CricketLens you'd swap get_player_stats
to hit a real stats API (Cricbuzz / ESPNcricinfo / a paid feed) behind an MCP tool;
the agent loop and models would not change. That is the Session 5 promise:
"rewrite the agent, keep the tools' contract."

Numbers below are illustrative, hand-authored sample data — not live stats.
"""

from __future__ import annotations

# key: (lowercased player name, format) -> stat dict
# Aliases let the entity-lookup step resolve casual names ("kohli" -> "Virat Kohli").
PLAYERS: dict[str, dict] = {
    "virat kohli": {
        "name": "Virat Kohli",
        "team": "India",
        "role": "Top-order batter",
        "stats": {
            "odi": {"matches": 30, "runs": 1620, "average": 58.2, "strike_rate": 96.4,
                     "last5_scores": [85, 102, 12, 56, 74]},
            "t20": {"matches": 25, "runs": 760, "average": 48.0, "strike_rate": 139.5,
                    "last5_scores": [38, 72, 9, 45, 61]},
            "test": {"matches": 20, "runs": 1380, "average": 41.8, "strike_rate": 55.1,
                     "last5_scores": [44, 0, 76, 121, 18]},
        },
    },
    "babar azam": {
        "name": "Babar Azam",
        "team": "Pakistan",
        "role": "Top-order batter",
        "stats": {
            "odi": {"matches": 28, "runs": 1510, "average": 55.9, "strike_rate": 89.7,
                    "last5_scores": [114, 9, 65, 48, 31]},
            "t20": {"matches": 26, "runs": 820, "average": 41.0, "strike_rate": 128.6,
                    "last5_scores": [56, 22, 70, 11, 41]},
            "test": {"matches": 18, "runs": 1290, "average": 47.7, "strike_rate": 58.3,
                     "last5_scores": [60, 81, 14, 33, 96]},
        },
    },
    "rohit sharma": {
        "name": "Rohit Sharma",
        "team": "India",
        "role": "Opening batter",
        "stats": {
            "odi": {"matches": 27, "runs": 1390, "average": 53.5, "strike_rate": 101.2,
                    "last5_scores": [131, 22, 8, 64, 90]},
            "t20": {"matches": 24, "runs": 690, "average": 33.0, "strike_rate": 146.2,
                    "last5_scores": [11, 88, 34, 5, 52]},
            "test": {"matches": 19, "runs": 1050, "average": 38.9, "strike_rate": 60.7,
                     "last5_scores": [12, 103, 6, 41, 28]},
        },
    },
    "kane williamson": {
        "name": "Kane Williamson",
        "team": "New Zealand",
        "role": "Top-order batter",
        "stats": {
            "odi": {"matches": 26, "runs": 1240, "average": 51.6, "strike_rate": 82.4,
                    "last5_scores": [54, 67, 45, 38, 71]},
            "t20": {"matches": 22, "runs": 560, "average": 31.1, "strike_rate": 122.8,
                    "last5_scores": [40, 33, 28, 51, 19]},
            "test": {"matches": 21, "runs": 1620, "average": 54.0, "strike_rate": 52.9,
                     "last5_scores": [88, 132, 24, 50, 9]},
        },
    },
    "joe root": {
        "name": "Joe Root",
        "team": "England",
        "role": "Top-order batter",
        "stats": {
            "odi": {"matches": 25, "runs": 1180, "average": 49.2, "strike_rate": 86.1,
                    "last5_scores": [61, 49, 33, 78, 22]},
            "t20": {"matches": 18, "runs": 420, "average": 28.0, "strike_rate": 126.5,
                    "last5_scores": [19, 44, 30, 12, 36]},
            "test": {"matches": 24, "runs": 2010, "average": 55.8, "strike_rate": 56.4,
                     "last5_scores": [118, 36, 90, 28, 142]},
        },
    },
}

# Casual aliases -> canonical key in PLAYERS
ALIASES: dict[str, str] = {
    "kohli": "virat kohli",
    "virat": "virat kohli",
    "babar": "babar azam",
    "rohit": "rohit sharma",
    "hitman": "rohit sharma",
    "williamson": "kane williamson",
    "kane": "kane williamson",
    "root": "joe root",
    "joe": "joe root",
}


def resolve_player_key(name: str) -> str | None:
    """Entity-lookup helper: map a casual name to a canonical dataset key."""
    n = name.strip().lower()
    if n in PLAYERS:
        return n
    if n in ALIASES:
        return ALIASES[n]
    # last-ditch: surname match
    for key in PLAYERS:
        if n and (n in key or key.split()[-1] == n):
            return key
    return None
