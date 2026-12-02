"""
Rule-based query handlers for common F1 questions.
These are fast, accurate, and don't require LLM calls.
"""

import re
from functools import lru_cache

# Common intent patterns
INTENT_PATTERNS = {
    "fastest_lap": [
        r"fastest\s+lap",
        r"who\s+had\s+the\s+fastest",
        r"fastest\s+laptime",
        r"best\s+lap",
    ],
    "race_winner": [
        r"who\s+won",
        r"winner",
        r"won\s+the\s+race",
        r"first\s+place",
        r"podium.*first",
    ],
    "pole_position": [
        r"pole\s+position",
        r"pole\s+sitter",
        r"who\s+got\s+pole",
        r"qualifying.*winner",
    ],
    "team_points": [
        r"team.*points",
        r"which\s+team.*most\s+points",
        r"constructor.*points",
        r"points.*team",
    ],
    "driver_points": [
        r"driver.*points",
        r"which\s+driver.*most\s+points",
    ],
    "most_wins": [
        r"won\s+most\s+races",
        r"most\s+wins",
        r"who\s+won\s+the\s+most",
        r"most\s+victories",
    ],
    "best_driver": [
        r"best\s+driver",
        r"who\s+is\s+the\s+best\s+driver",
        r"who\s+was\s+the\s+best\s+driver",
        r"champion",
        r"top\s+driver",
    ],
    "most_poles": [
        r"most\s+pole\s+positions",
        r"most\s+poles",
        r"who\s+had\s+the\s+most\s+pole",
    ],
    "worst_driver": [
        r"worst\s+driver",
        r"worst\s+performer",
        r"least\s+points",
        r"fewest\s+points",
    ],
    "championship": [
        r"championship",
        r"champion",
        r"won\s+the\s+.*championship",
        r"championship\s+winner",
        r"world\s+champion",
        r"driver.*champion",
    ],
}


# Circuit nicknames people use instead of the official event name.
RACE_ALIASES = {
    "silverstone": "British Grand Prix",
    "spa": "Belgian Grand Prix",
    "monza": "Italian Grand Prix",
    "imola": "Emilia Romagna Grand Prix",
    "interlagos": "São Paulo Grand Prix",
    "brazil": "São Paulo Grand Prix",
    "brazilian": "São Paulo Grand Prix",
    "sao paulo": "São Paulo Grand Prix",
    "suzuka": "Japanese Grand Prix",
    "baku": "Azerbaijan Grand Prix",
    "jeddah": "Saudi Arabian Grand Prix",
    "saudi": "Saudi Arabian Grand Prix",
    "cota": "United States Grand Prix",
    "austin": "United States Grand Prix",
    "vegas": "Las Vegas Grand Prix",
    "mexico": "Mexico City Grand Prix",
    "melbourne": "Australian Grand Prix",
    "zandvoort": "Dutch Grand Prix",
    "barcelona": "Spanish Grand Prix",
    "montreal": "Canadian Grand Prix",
    "abu dhabi": "Abu Dhabi Grand Prix",
    "yas marina": "Abu Dhabi Grand Prix",
}

# Driver abbreviations that are not simply the first three letters of the surname.
DRIVER_ALIASES = {
    "schumacher": "MSC",
    "de vries": "DEV",
    "perez": "PER",
    "pérez": "PER",
    "checo": "PER",
    "hulkenberg": "HUL",
    "hülkenberg": "HUL",
    "raikkonen": "RAI",
    "räikkönen": "RAI",
    "kimi": "ANT",
    "max": "VER",
    "lewis": "HAM",
}

ORDINALS = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
    "last": None,
}


@lru_cache(maxsize=1)
def _known_events() -> dict[str, str]:
    """Map lower-case short names ("monaco", "abu dhabi") to official event names from the DB."""
    from .db_loader import get_db_connection

    names = {}
    try:
        with get_db_connection() as conn:
            for (name,) in conn.execute("SELECT DISTINCT event_name FROM results"):
                names[name.lower()] = name
                short = name.lower().replace(" grand prix", "").strip()
                names.setdefault(short, name)
    except Exception:
        pass
    return names


@lru_cache(maxsize=1)
def _known_drivers() -> set[str]:
    from .db_loader import get_db_connection

    try:
        with get_db_connection() as conn:
            return {d for (d,) in conn.execute("SELECT DISTINCT Driver FROM results") if d}
    except Exception:
        return set()


def extract_year_and_race(question: str) -> tuple[int | None, str | None]:
    """
    Extract year and race name from question.

    Matches official event names ("Abu Dhabi Grand Prix"), their short forms
    ("Abu Dhabi") and common circuit nicknames ("Silverstone", "Spa").
    """
    year_match = re.search(r"\b(20\d{2})\b", question)
    year = int(year_match.group(1)) if year_match else None

    q = question.lower()
    candidates = {**_known_events(), **{k: v for k, v in RACE_ALIASES.items()}}
    # Longest match first so "abu dhabi grand prix" beats "abu dhabi".
    for key in sorted(candidates, key=len, reverse=True):
        if re.search(rf"\b{re.escape(key)}\b", q):
            return year, candidates[key]
    return year, None


def extract_driver(question: str) -> str | None:
    """Find a driver abbreviation (e.g. "VER") from a surname, nickname or the abbreviation itself."""
    known = _known_drivers()
    q = question.lower()
    for alias, code in DRIVER_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", q) and (not known or code in known):
            return code
    for word in re.findall(r"[A-Za-zÀ-ÿ]+", question):
        if word.isupper() and len(word) == 3 and word in known:
            return word
        code = word[:3].upper()
        if len(word) >= 4 and word[0].isupper() and code in known:
            return code
    return None


def extract_position(question: str) -> int | None:
    """Find a finishing position: "2nd", "P2", "second", "position 2"."""
    q = question.lower()
    m = re.search(r"\b(?:p|position\s*)(\d{1,2})\b", q) or re.search(r"\b(\d{1,2})(?:st|nd|rd|th)\b", q)
    if m:
        return int(m.group(1))
    for word, pos in ORDINALS.items():
        if pos and re.search(rf"\b{word}\b", q):
            return pos
    return None


def handle_fastest_lap(question: str) -> str | None:
    """
    Generate SQL for fastest lap queries.

    Example: "Who had the fastest lap in Monaco 2023?"

    Note: SQL uses string formatting but is validated before execution.
    The chatbot.execute_query() method will validate the SQL is read-only.
    """
    year, race_name = extract_year_and_race(question)

    if not year or not race_name:
        return None  # Cannot handle without year and race

    # Escape single quotes in race name (SQL injection prevention)
    race_name_escaped = race_name.replace("'", "''")

    # Query for fastest lap in race session
    sql = f"""
    SELECT 
        Driver,
        TeamName,
        MIN(LapTime) as FastestLapTime,
        event_year,
        event_name
    FROM laps
    WHERE event_year = {year}
        AND event_name = '{race_name_escaped}'
        AND session_type = 'R'
        AND LapTime IS NOT NULL
        AND LapTime != 'NaT'
        AND LapTime != ''
    GROUP BY Driver, TeamName, event_year, event_name
    ORDER BY FastestLapTime ASC
    LIMIT 1
    """

    return sql.strip()


def handle_race_winner(question: str) -> str | None:
    """
    Generate SQL for race winner queries.

    Example: "Who won the Bahrain Grand Prix in 2024?"
    """
    year, race_name = extract_year_and_race(question)

    if not year or not race_name:
        return None

    race_name_escaped = race_name.replace("'", "''")

    sql = f"""
    SELECT 
        Driver,
        TeamName,
        Position as FinishPosition,
        event_year,
        event_name
    FROM results
    WHERE event_year = {year}
        AND event_name = '{race_name_escaped}'
        AND session_type = 'R'
        AND Position = 1
    LIMIT 1
    """

    return sql.strip()


def handle_pole_position(question: str) -> str | None:
    """
    Generate SQL for pole position queries.

    Example: "Who got pole position in Monaco 2023?"
    """
    year, race_name = extract_year_and_race(question)

    if not year or not race_name:
        return None

    race_name_escaped = race_name.replace("'", "''")

    sql = f"""
    SELECT 
        Driver,
        TeamName,
        GridPosition,
        event_year,
        event_name
    FROM results
    WHERE event_year = {year}
        AND event_name = '{race_name_escaped}'
        AND session_type = 'Q'
        AND Position = 1
    LIMIT 1
    """

    return sql.strip()


def handle_team_points(question: str) -> str | None:
    """
    Generate SQL for team points queries.

    Example: "Which team scored the most points in 2022?"
    """
    year_match = re.search(r"\b(20\d{2})\b", question)
    year = int(year_match.group(1)) if year_match else None

    if not year:
        return None

    # Check if Points column exists, otherwise we can't answer
    # For now, return a query that would work if Points exists
    sql = f"""
    SELECT 
        TeamName,
        SUM(CAST(Points AS REAL)) as TotalPoints
    FROM results
    WHERE event_year = {year}
        AND session_type = 'R'
        AND Points IS NOT NULL
    GROUP BY TeamName
    ORDER BY TotalPoints DESC
    LIMIT 1
    """

    return sql.strip()


def handle_most_wins(question: str) -> str | None:
    """
    Generate SQL for "who won most races" queries.

    Example: "Who won most races in 2023?"
    """
    year_match = re.search(r"\b(20\d{2})\b", question)
    year = int(year_match.group(1)) if year_match else None

    if not year:
        return None

    sql = f"""
    SELECT 
        Driver,
        TeamName,
        COUNT(*) as Wins
    FROM results
    WHERE event_year = {year}
        AND session_type = 'R'
        AND Position = 1
    GROUP BY Driver, TeamName
    ORDER BY Wins DESC
    LIMIT 1
    """

    return sql.strip()


def handle_best_driver(question: str) -> str | None:
    """
    Generate SQL for "best driver" queries (most points).

    Example: "Who was the best driver in 2023?"
    """
    year_match = re.search(r"\b(20\d{2})\b", question)
    year = int(year_match.group(1)) if year_match else None

    if not year:
        return None

    sql = f"""
    SELECT 
        Driver,
        TeamName,
        SUM(CAST(Points AS REAL)) as TotalPoints
    FROM results
    WHERE event_year = {year}
        AND session_type = 'R'
        AND Points IS NOT NULL
    GROUP BY Driver, TeamName
    ORDER BY TotalPoints DESC
    LIMIT 1
    """

    return sql.strip()


def handle_most_poles(question: str) -> str | None:
    """
    Generate SQL for "most pole positions" queries.

    Example: "Who had the most pole positions in 2023?"
    """
    year_match = re.search(r"\b(20\d{2})\b", question)
    year = int(year_match.group(1)) if year_match else None

    if not year:
        return None

    sql = f"""
    SELECT 
        Driver,
        TeamName,
        COUNT(*) as Poles
    FROM results
    WHERE event_year = {year}
        AND session_type = 'Q'
        AND Position = 1
    GROUP BY Driver, TeamName
    ORDER BY Poles DESC
    LIMIT 1
    """

    return sql.strip()


def handle_worst_driver(question: str) -> str | None:
    """
    Generate SQL for "worst driver" queries - converts to objective metrics.

    Examples:
    - "Who was the worst driver in 2023?" → Driver with fewest points
    - "Who had the least points in 2023?" → Driver with fewest points
    """
    year_match = re.search(r"\b(20\d{2})\b", question)
    year = int(year_match.group(1)) if year_match else None

    if not year:
        return None

    # Convert "worst" to "fewest points" (objective metric)
    sql = f"""
    SELECT 
        Driver,
        TeamName,
        SUM(CAST(Points AS REAL)) as TotalPoints
    FROM results
    WHERE event_year = {year}
        AND session_type = 'R'
        AND Points IS NOT NULL
    GROUP BY Driver, TeamName
    HAVING TotalPoints IS NOT NULL
    ORDER BY TotalPoints ASC
    LIMIT 1
    """

    return sql.strip()


def handle_championship(question: str) -> str | None:
    """
    Generate SQL for championship queries - driver with most points in a year.

    Examples:
    - "Who won the 2025 championship?" → Driver with most points in 2025
    - "Who was the 2023 champion?" → Driver with most points in 2023
    - "2024 championship winner" → Driver with most points in 2024
    """
    year_match = re.search(r"\b(20\d{2})\b", question)
    year = int(year_match.group(1)) if year_match else None

    if not year:
        return None

    # Championship = Driver with most points across all races in the year
    sql = f"""
    SELECT 
        Driver,
        TeamName,
        SUM(CAST(Points AS REAL)) as TotalPoints,
        COUNT(*) as Races
    FROM results
    WHERE event_year = {year}
        AND session_type = 'R'
        AND Points IS NOT NULL
    GROUP BY Driver, TeamName
    HAVING TotalPoints IS NOT NULL
    ORDER BY TotalPoints DESC
    LIMIT 1
    """

    return sql.strip()


def handle_finishing_position(question: str) -> str | None:
    """Example: "Who finished 2nd in Monaco 2024?" """
    year, race_name = extract_year_and_race(question)
    pos = extract_position(question)
    if not year or not race_name or not pos:
        return None
    race = race_name.replace("'", "''")
    return f"""
    SELECT Driver, TeamName, Position AS FinishPosition, GridPosition, event_year, event_name
    FROM results
    WHERE event_year = {year} AND event_name = '{race}' AND session_type = 'R' AND Position = {pos}
    LIMIT 1
    """.strip()


def handle_podium_count(question: str) -> str | None:
    """Example: "How many podiums did Verstappen get in 2024?" """
    year_match = re.search(r"\b(20\d{2})\b", question)
    driver = extract_driver(question)
    if not driver:
        return None
    year_filter = f"AND event_year = {int(year_match.group(1))}" if year_match else ""
    return f"""
    SELECT Driver, COUNT(*) AS Podiums,
           SUM(CASE WHEN Position = 1 THEN 1 ELSE 0 END) AS Wins
    FROM results
    WHERE Driver = '{driver}' AND session_type = 'R' AND Position BETWEEN 1 AND 3 {year_filter}
    GROUP BY Driver
    """.strip()


def handle_driver_wins(question: str) -> str | None:
    """Example: "How many races did Hamilton win in 2021?" """
    year_match = re.search(r"\b(20\d{2})\b", question)
    driver = extract_driver(question)
    if not driver:
        return None
    year_filter = f"AND event_year = {int(year_match.group(1))}" if year_match else ""
    return f"""
    SELECT Driver, COUNT(*) AS Wins
    FROM results
    WHERE Driver = '{driver}' AND session_type = 'R' AND Position = 1 {year_filter}
    GROUP BY Driver
    """.strip()


# Intents are tried in this order; the first handler that can build a query wins.
# Specific questions ("how many podiums", "finished 2nd") come before broad ones ("won").
INTENT_ORDER = [
    ("podium_count", r"how\s+many\s+podiums|podium\s+count|podiums?\s+did"),
    ("driver_wins", r"how\s+many\s+(?:races|wins|grands?\s+prix)"),
    ("finishing_position", r"finish(?:ed)?\s+(?:in\s+)?(?:p?\d|\w+(?:st|nd|rd|th)\b|first|second|third)"),
    ("most_poles", "|".join(INTENT_PATTERNS["most_poles"])),
    ("pole_position", "|".join(INTENT_PATTERNS["pole_position"])),
    ("fastest_lap", "|".join(INTENT_PATTERNS["fastest_lap"])),
    ("championship", "|".join(INTENT_PATTERNS["championship"])),
    ("most_wins", "|".join(INTENT_PATTERNS["most_wins"])),
    ("race_winner", "|".join(INTENT_PATTERNS["race_winner"])),
    ("team_points", "|".join(INTENT_PATTERNS["team_points"])),
    ("worst_driver", "|".join(INTENT_PATTERNS["worst_driver"])),
    ("best_driver", "|".join(INTENT_PATTERNS["best_driver"] + INTENT_PATTERNS["driver_points"])),
]

HANDLERS = {
    "podium_count": lambda q: handle_podium_count(q),
    "driver_wins": lambda q: handle_driver_wins(q),
    "finishing_position": lambda q: handle_finishing_position(q),
    "most_poles": lambda q: handle_most_poles(q),
    "pole_position": lambda q: handle_pole_position(q),
    "fastest_lap": lambda q: handle_fastest_lap(q),
    "championship": lambda q: handle_championship(q),
    "most_wins": lambda q: handle_most_wins(q),
    "race_winner": lambda q: handle_race_winner(q),
    "team_points": lambda q: handle_team_points(q),
    "worst_driver": lambda q: handle_worst_driver(q),
    "best_driver": lambda q: handle_best_driver(q),
}


def detect_intent(question: str) -> str | None:
    """Return the first intent whose pattern matches the question, or None."""
    q = question.lower()
    for intent, pattern in INTENT_ORDER:
        if re.search(pattern, q):
            return intent
    return None


def get_rule_based_sql(question: str) -> str | None:
    """
    Try every matching intent in priority order and return the first SQL a
    handler can build (a handler returns None when it lacks a year, race, etc.).
    """
    q = question.lower()
    for intent, pattern in INTENT_ORDER:
        if re.search(pattern, q):
            sql = HANDLERS[intent](question)
            if sql:
                return sql
    return None
