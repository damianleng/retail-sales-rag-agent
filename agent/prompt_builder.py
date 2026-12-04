"""Prompt helpers: date-phrase resolution, output-shape hints and the schema block.

Reused from the earlier RAG project: resolve_temporal_references() rewrites relative
dates against the END of the dataset (2016-05-22), not today's date, so "last year"
means 2015 and "last 4 weeks" means the four weeks before 2016-05-22.
"""

import re
from datetime import datetime, timedelta

OUTPUT_SHAPE_MAP = [
    (["top", "best", "highest", "largest", "most"],   "Return results as a ranked list ordered by the relevant metric descending."),
    (["bottom", "lowest", "least", "worst"],          "Return results as a ranked list ordered by the relevant metric ascending."),
    (["compare", "vs", "versus", "difference"],       "Return results grouped for direct comparison."),
    (["trend", "over time", "week-over-week", "wow"], "Return results ordered by date ascending for trend analysis."),
    (["how many", "percentage", "share of"],          "If the result is a single number, use answer_type single_value with an empty data array."),
]


# --- Layer 2: Temporal Resolution ---

# Quarter definitions: Q -> (month-day start, month-day end)
_QUARTER_RANGES = {
    "q1": ("01-01", "03-31"),
    "q2": ("04-01", "06-30"),
    "q3": ("07-01", "09-30"),
    "q4": ("10-01", "12-31"),
}

# Half-year definitions
_HALF_RANGES = {
    "h1": ("01-01", "06-30"),
    "h2": ("07-01", "12-31"),
}


def _parse_latest_date(latest_date: str) -> str:
    """Extract a clean YYYY-MM-DD string from db.run() output.

    Handles two formats db.run() may return:
      - "[('2024-12-25',)]"              -> ISO string
      - "[(datetime.date(2024, 12, 25),)]" -> Python date repr
    """
    # ISO format: YYYY-MM-DD
    match = re.search(r"\d{4}-\d{2}-\d{2}", latest_date)
    if match:
        return match.group(0)

    # Python datetime.date repr: datetime.date(YYYY, M, D)
    match = re.search(r"datetime\.date\((\d{4}),\s*(\d{1,2}),\s*(\d{1,2})\)", latest_date)
    if match:
        year, month, day = match.group(1), match.group(2).zfill(2), match.group(3).zfill(2)
        return f"{year}-{month}-{day}"

    return latest_date.strip()


def resolve_temporal_references(question: str, latest_date: str) -> str:
    """
    Layer 2: Replace ambiguous temporal references in the question
    with concrete date values from the dataset.

    Args:
        question:    The original user question.
        latest_date: The most recent Date value in the dataset (fetched at startup).

    Returns:
        The question with temporal references resolved to actual dates.
    """
    clean_date = _parse_latest_date(latest_date)
    latest_year = clean_date[:4]
    last_year = str(int(latest_year) - 1)
    latest_dt = datetime.strptime(clean_date, "%Y-%m-%d")

    result = question

    def _last_year_with(start_md: str, end_md: str) -> str:
        """Most recent year in which the period (MM-DD range) is fully covered by the data."""
        return latest_year if f"{latest_year}-{end_md}" <= clean_date else last_year

    # "last week" -> "the week ending 2024-12-25"
    result = re.sub(
        r"\blast week\b",
        f"the week ending {clean_date}",
        result, flags=re.IGNORECASE
    )

    # "N weeks ago" -> actual date N weeks before latest_date
    def _replace_weeks_ago(m: re.Match) -> str:
        n = int(m.group(1))
        d = latest_dt - timedelta(weeks=n)
        return f"the week ending {d.strftime('%Y-%m-%d')}"

    result = re.sub(
        r"\b(\d+)\s+weeks?\s+ago\b",
        _replace_weeks_ago,
        result, flags=re.IGNORECASE
    )

    # "last N weeks" -> "weeks between {start} and {latest_date}"
    def _replace_last_n_weeks(m: re.Match) -> str:
        n = int(m.group(1))
        start = latest_dt - timedelta(weeks=n)
        return f"weeks between {start.strftime('%Y-%m-%d')} and {clean_date}"

    result = re.sub(
        r"\blast\s+(\d+)\s+weeks?\b",
        _replace_last_n_weeks,
        result, flags=re.IGNORECASE
    )

    # "recent" / "recently" / "latest" -> "as of 2024-12-25"
    result = re.sub(
        r"\b(recent|recently|latest)\b",
        f"as of {clean_date}",
        result, flags=re.IGNORECASE
    )

    # "year to date" / "YTD" -> "weeks between {latest_year}-01-01 and {latest_date}"
    result = re.sub(
        r"\b(year to date|ytd)\b",
        f"weeks between {latest_year}-01-01 and {clean_date}",
        result, flags=re.IGNORECASE
    )

    # "this year" / "current year" -> "2024"
    result = re.sub(
        r"\b(this year|current year)\b",
        latest_year,
        result, flags=re.IGNORECASE
    )

    # "last year" -> "2023"
    result = re.sub(
        r"\blast year\b",
        last_year,
        result, flags=re.IGNORECASE
    )

    # "N years ago" -> e.g. "3 years ago" -> "2021"
    def _replace_years_ago(m: re.Match) -> str:
        n = int(m.group(1))
        return str(int(latest_year) - n)

    result = re.sub(
        r"\b(\d+)\s+years?\s+ago\b",
        _replace_years_ago,
        result, flags=re.IGNORECASE
    )

    # "last N years" -> "between {year-N} and {latest_year}"
    def _replace_last_n_years(m: re.Match) -> str:
        n = int(m.group(1))
        return f"between {int(latest_year) - n} and {latest_year}"

    result = re.sub(
        r"\blast\s+(\d+)\s+years?\b",
        _replace_last_n_years,
        result, flags=re.IGNORECASE
    )

    # "Q1 2024" or "Q3 2023" (with explicit year) -> "weeks between YYYY-MM-DD and YYYY-MM-DD"
    # "Q1" or "Q3" (no year) -> use latest_year
    def _replace_quarter(m: re.Match) -> str:
        q = m.group(1).lower()
        start, end = _QUARTER_RANGES[q]
        year = m.group(3) or _last_year_with(start, end)
        return f"weeks between {year}-{start} and {year}-{end}"

    result = re.sub(
        r"\b(Q[1-4])(\s+(\d{4}))?\b",
        _replace_quarter,
        result, flags=re.IGNORECASE
    )

    # "H1 2024" / "H2" (with or without year)
    def _replace_half_abbrev(m: re.Match) -> str:
        h = m.group(1).lower()
        start, end = _HALF_RANGES[h]
        year = m.group(3) or _last_year_with(start, end)
        return f"weeks between {year}-{start} and {year}-{end}"

    result = re.sub(
        r"\b(H[12])(\s+(\d{4}))?\b",
        _replace_half_abbrev,
        result, flags=re.IGNORECASE
    )

    # "first half of 2024" / "second half" / "first half" (no year)
    def _replace_half_text(m: re.Match) -> str:
        which = m.group(1).lower()
        h = "h1" if "first" in which else "h2"
        start, end = _HALF_RANGES[h]
        year = m.group(3) or _last_year_with(start, end)
        return f"weeks between {year}-{start} and {year}-{end}"

    result = re.sub(
        r"\b(first half|second half)(\s+(?:of\s+)?(\d{4}))?\b",
        _replace_half_text,
        result, flags=re.IGNORECASE
    )

    # "beginning of year" / "start of year" / "beginning of 2024" / "start of 2024"
    def _replace_start_of_year(m: re.Match) -> str:
        year = m.group(1) if m.group(1) else latest_year
        return f"weeks between {year}-01-01 and {year}-03-31"

    result = re.sub(
        r"\b(?:beginning|start)\s+of\s+(?:the\s+)?(?:year|(\d{4}))\b",
        _replace_start_of_year,
        result, flags=re.IGNORECASE
    )

    return result


# --- Layer 3: Output Shape Hint ---

def detect_output_shape(question: str) -> str:
    """
    Layer 3: Detect the expected output shape from the question
    and return a formatting instruction to append to the prompt.
    Returns an empty string if no pattern matches.
    """
    question_lower = question.lower()
    for keywords, hint in OUTPUT_SHAPE_MAP:
        if any(kw in question_lower for kw in keywords):
            return f"Output format hint: {hint}"
    return ""


# --- Schema block for the system prompt -------------------------------------------

TABLE_DOCS = {
    "fact_sales": "Daily unit sales per item and store (~47M rows). Only days on which the item "
                  "was on sale (had a price). Partitioned by state_id and year: filter on them when you can.",
    "dim_item": "3,049 items. item_id -> dept_id -> cat_id. Items are anonymized (no product names).",
    "dim_store": "10 stores: CA_1-CA_4, TX_1-TX_3, WI_1-WI_3.",
    "dim_calendar": "One row per date 2011-01-29..2016-06-19 (includes the 28 forecast days). "
                    "wm_yr_wk is Walmart's week id; events and SNAP flags per state.",
    "agg_store_dept_daily": "Pre-aggregated store x department x day (~136k rows), with state_id and "
                            "cat_id included. Use this first for store, department, category or state questions.",
    "agg_state_cat_weekly": "Pre-aggregated state x category x Walmart week. Fastest for state or category "
                            "trends. The last week (2016-05-21) has only 2 days of data.",
    "forecasts": "Demand forecasts written by the Spark MLlib models. Use the get_forecast tool, "
                 "not raw SQL, so the champion model's run is selected.",
}

COLUMN_NOTES = {
    "revenue": "units x sell_price (USD)",
    "sell_price": "weekly shelf price (USD)",
    "wm_yr_wk": "Walmart week id, e.g. 11101",
    "snap_ca": "1 if a SNAP benefit day in California",
    "snap_tx": "1 if a SNAP benefit day in Texas",
    "snap_wi": "1 if a SNAP benefit day in Wisconsin",
    "event_type_1": "Sporting | Cultural | National | Religious",
    "week_start": "first day (Saturday) of the Walmart week",
    "days": "days of sales data in the week (7, or 2 for the last week)",
}


def build_schema_context(db, include: list[str] | None = None) -> str:
    """Describe the lake's views (names and types come from DuckDB itself, so they never drift)."""
    lines = [
        "--- DATA (DuckDB SQL dialect; views over Parquet) ---",
        f"Sales data covers 2011-01-29 to {db.data_end_date()} (inclusive).",
        "Category -> departments: FOODS (FOODS_1-3), HOBBIES (HOBBIES_1-2), HOUSEHOLD (HOUSEHOLD_1-2).",
        "States: CA, TX, WI. Join dim_item on item_id and dim_store on store_id; join dim_calendar on date.",
        "",
    ]
    for table in db.tables:
        if include is not None and table not in include:
            continue
        cols = ", ".join(
            f"{name} {typ}" + (f" -- {COLUMN_NOTES[name]}" if name in COLUMN_NOTES else "")
            for name, typ in db.describe(table)
        )
        lines.append(f"{table}: {TABLE_DOCS.get(table, '')}\n  columns: {cols}")
    lines.append("--- END DATA ---")
    return "\n".join(lines)
