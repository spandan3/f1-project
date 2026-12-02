"""
Rule-based query handlers for common F1 questions.
These are fast, accurate, and don't require LLM calls.
"""

import re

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
RACE_ALIASES: dict[str, tuple[str, ...]] = {
    # Some events were renamed, so an alias lists every name it has had.
    "silverstone": ("British Grand Prix",),
    "spa": ("Belgian Grand Prix",),
    "monza": ("Italian Grand Prix",),
    "imola": ("Emilia Romagna Grand Prix",),
    "interlagos": ("São Paulo Grand Prix", "Brazilian Grand Prix"),
    "brazil": ("São Paulo Grand Prix", "Brazilian Grand Prix"),
    "brazilian": ("São Paulo Grand Prix", "Brazilian Grand Prix"),
    "sao paulo": ("São Paulo Grand Prix", "Brazilian Grand Prix"),
    "suzuka": ("Japanese Grand Prix",),
    "baku": ("Azerbaijan Grand Prix",),
    "jeddah": ("Saudi Arabian Grand Prix",),
    "saudi": ("Saudi Arabian Grand Prix",),
    "cota": ("United States Grand Prix",),
    "austin": ("United States Grand Prix",),
    "vegas": ("Las Vegas Grand Prix",),
    "mexico": ("Mexico City Grand Prix", "Mexican Grand Prix"),
    "mexican": ("Mexico City Grand Prix", "Mexican Grand Prix"),
    "melbourne": ("Australian Grand Prix",),
    "zandvoort": ("Dutch Grand Prix",),
    "barcelona": ("Spanish Grand Prix", "Barcelona Grand Prix"),
    "montreal": ("Canadian Grand Prix",),
    "abu dhabi": ("Abu Dhabi Grand Prix",),
    "yas marina": ("Abu Dhabi Grand Prix",),
}

# Driver abbreviations that are not simply the first three letters of the surname.
DRIVER_ALIASES = {
    # Surnames (2018-2025 grid) and nicknames -> abbreviation. Matching is case-insensitive.
    "verstappen": "VER",
    "max": "VER",
    "hamilton": "HAM",
    "lewis": "HAM",
    "leclerc": "LEC",
    "sainz": "SAI",
    "perez": "PER",
    "pérez": "PER",
    "checo": "PER",
    "russell": "RUS",
    "norris": "NOR",
    "piastri": "PIA",
    "alonso": "ALO",
    "stroll": "STR",
    "ocon": "OCO",
    "gasly": "GAS",
    "albon": "ALB",
    "tsunoda": "TSU",
    "bottas": "BOT",
    "zhou": "ZHO",
    "magnussen": "MAG",
    "hulkenberg": "HUL",
    "hülkenberg": "HUL",
    "ricciardo": "RIC",
    "sargeant": "SAR",
    "lawson": "LAW",
    "bearman": "BEA",
    "colapinto": "COL",
    "antonelli": "ANT",
    "bortoleto": "BOR",
    "hadjar": "HAD",
    "doohan": "DOO",
    "vettel": "VET",
    "raikkonen": "RAI",
    "räikkönen": "RAI",
    "latifi": "LAT",
    "giovinazzi": "GIO",
    "mazepin": "MAZ",
    "schumacher": "MSC",
    "de vries": "DEV",
    "grosjean": "GRO",
    "kvyat": "KVY",
    "kubica": "KUB",
    "hartley": "HAR",
    "ericsson": "ERI",
    "sirotkin": "SIR",
    "vandoorne": "VAN",
    "aitken": "AIT",
    "fittipaldi": "FIT",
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


_db_cache: dict[str, object] = {}


def _cached(key: str, loader):
    """Memoise a database lookup, but only once it succeeds (so a missing DB is retried)."""
    if key not in _db_cache:
        from .db_loader import get_db_connection

        try:
            with get_db_connection() as conn:
                _db_cache[key] = loader(conn)
        except Exception:
            return loader(None)
    return _db_cache[key]


def _events_by_year() -> dict[int, set[str]]:
    def load(conn):
        out: dict[int, set[str]] = {}
        if conn is not None:
            for year, name in conn.execute("SELECT DISTINCT event_year, event_name FROM results"):
                out.setdefault(int(year), set()).add(name)
        return out

    return _cached("events", load)


def _known_events() -> dict[str, tuple[str, ...]]:
    """Map lower-case names and short names ("monaco", "abu dhabi") to official event names."""
    names: dict[str, tuple[str, ...]] = {}
    for events in _events_by_year().values():
        for name in events:
            names[name.lower()] = (name,)
            names.setdefault(name.lower().replace(" grand prix", "").strip(), (name,))
    return names


def _known_drivers() -> set[str]:
    def load(conn):
        if conn is None:
            return set()
        return {d for (d,) in conn.execute("SELECT DISTINCT Driver FROM results") if d}

    return _cached("drivers", load)


def extract_year_and_race(question: str) -> tuple[int | None, str | None]:
    """
    Extract year and race name from question.

    Matches official event names ("Abu Dhabi Grand Prix"), their short forms
    ("Abu Dhabi") and common circuit nicknames ("Silverstone", "Spa").
    """
    year_match = re.search(r"\b(20\d{2})\b", question)
    year = int(year_match.group(1)) if year_match else None

    q = question.lower()
    candidates = {**_known_events(), **RACE_ALIASES}
    held = _events_by_year().get(year, set()) if year else set()
    # Longest match first so "abu dhabi grand prix" beats "abu dhabi".
    for key in sorted(candidates, key=len, reverse=True):
        if re.search(rf"\b{re.escape(key)}\b", q):
            names = candidates[key]
            # Pick the name the event had in that season (e.g. Brazilian GP before 2021).
            return year, next((n for n in names if n in held), names[0])
    return year, None


def extract_driver(question: str) -> str | None:
    """Find a driver abbreviation (e.g. "VER") from a surname, nickname or the abbreviation itself."""
    known = _known_drivers()
    q = question.lower()
    for alias, code in sorted(DRIVER_ALIASES.items(), key=lambda kv: -len(kv[0])):
        if re.search(rf"\b{re.escape(alias)}\b", q):
            return code
    # Three-letter codes typed directly, e.g. "VER" or "nor".
    for word in re.findall(r"\b[A-Za-z]{3}\b", question):
        if word.upper() in known and (word.isupper() or word.lower() not in _COMMON_WORDS):
            return word.upper()
    return None


_COMMON_WORDS = {
    "who",
    "won",
    "how",
    "the",
    "did",
    "get",
    "per",
    "for",
    "and",
    "has",
    "had",
    "was",
    "bot",
    "law",
}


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
    SELECT '{driver}' AS Driver,
           COALESCE(SUM(CASE WHEN Position BETWEEN 1 AND 3 THEN 1 ELSE 0 END), 0) AS Podiums,
           COALESCE(SUM(CASE WHEN Position = 1 THEN 1 ELSE 0 END), 0) AS Wins
    FROM results
    WHERE Driver = '{driver}' AND session_type = 'R' {year_filter}
    """.strip()


def handle_driver_wins(question: str) -> str | None:
    """Example: "How many races did Hamilton win in 2021?" """
    year_match = re.search(r"\b(20\d{2})\b", question)
    driver = extract_driver(question)
    if not driver:
        return None
    year_filter = f"AND event_year = {int(year_match.group(1))}" if year_match else ""
    return f"""
    SELECT '{driver}' AS Driver, COALESCE(SUM(CASE WHEN Position = 1 THEN 1 ELSE 0 END), 0) AS Wins
    FROM results
    WHERE Driver = '{driver}' AND session_type = 'R' {year_filter}
    """.strip()


# Intents are tried in this order; the first handler that can build a query wins.
# Specific questions ("how many podiums", "finished 2nd") come before broad ones ("won").
INTENT_ORDER = [
    ("team_wins", r"(?:team|constructor)s?\b.*\bmost\s+(?:wins|victories|races)"),
    ("standings_position", r"(?:finish|place|came|end)\w*\s+.*\b(?:championship|standings)"),
    (
        "team_points",
        r"(?:constructor|team)s?'?\s+(?:championship|title|standings)|(?:team|constructor).*points",
    ),
    ("podium_count", r"how\s+many\s+podiums|podium\s+count|podiums?\s+did"),
    ("driver_wins", r"how\s+many\s+(?:races|wins|grands?\s+prix)"),
    ("most_poles", "|".join(INTENT_PATTERNS["most_poles"])),
    (
        "pole_position",
        "|".join(INTENT_PATTERNS["pole_position"]) + r"|\bpole\b|(?:first|fastest|top)\s+in\s+qualifying",
    ),
    ("finishing_position", r"finish(?:ed)?\s+(?:in\s+)?(?:p?\d|\w+(?:st|nd|rd|th)\b|first|second|third)"),
    ("fastest_lap", "|".join(INTENT_PATTERNS["fastest_lap"])),
    ("championship", "|".join(INTENT_PATTERNS["championship"])),
    ("most_wins", "|".join(INTENT_PATTERNS["most_wins"])),
    ("race_winner", "|".join(INTENT_PATTERNS["race_winner"])),
    ("worst_driver", "|".join(INTENT_PATTERNS["worst_driver"])),
    ("best_driver", "|".join(INTENT_PATTERNS["best_driver"] + INTENT_PATTERNS["driver_points"])),
]

HANDLERS = {
    "team_wins": lambda q: handle_team_wins(q),
    "standings_position": lambda q: handle_standings_position(q),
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


def handle_standings_position(question: str) -> str | None:
    """Example: "Who finished second in the 2023 championship?" """
    year_match = re.search(r"\b(20\d{2})\b", question)
    pos = extract_position(question)
    if not year_match or not pos:
        return None
    is_team = bool(re.search(r"constructor|team", question.lower()))
    who = "TeamName" if is_team else "Driver, TeamName"
    group = "TeamName" if is_team else "Driver, TeamName"
    return f"""
    SELECT {who}, SUM(CAST(Points AS REAL)) AS TotalPoints, {pos} AS StandingsPosition
    FROM results
    WHERE event_year = {int(year_match.group(1))} AND session_type = 'R' AND Points IS NOT NULL
    GROUP BY {group}
    ORDER BY TotalPoints DESC
    LIMIT 1 OFFSET {pos - 1}
    """.strip()


def handle_team_wins(question: str) -> str | None:
    """Example: "Which team had the most wins in 2023?" """
    year_match = re.search(r"\b(20\d{2})\b", question)
    if not year_match:
        return None
    return f"""
    SELECT TeamName, COUNT(*) AS TeamWins
    FROM results
    WHERE event_year = {int(year_match.group(1))} AND session_type = 'R' AND Position = 1
    GROUP BY TeamName
    ORDER BY TeamWins DESC
    LIMIT 1
    """.strip()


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
    if re.search(r"\bsprint", q):
        return None  # The database has Grand Prix and qualifying sessions only.
    for intent, pattern in INTENT_ORDER:
        if re.search(pattern, q):
            sql = HANDLERS[intent](question)
            if sql:
                return sql
    return None
