# db.py

from supabase import create_client
from dotenv import load_dotenv
import os

load_dotenv()

def get_client():
    # Service-role key is needed for materialize writes and bypasses RLS.
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY") or os.getenv("SUPABASE_KEY")
    return create_client(os.getenv("SUPABASE_URL"), key)

supabase = get_client()

# Unique key per table, appended to every paged query. Without a total order
# Postgres may return rows in a different order for each page, so offset paging
# repeats some rows and skips others: unordered, game_skater_stats came back
# with ~36% of rows duplicated and as many missing, different on every load,
# which made predictions change from run to run.
PAGE_ORDER = {
    "games": ("id",),
    "game_advanced_stats": ("game_id", "team_id"),
    "game_goalie_advanced_stats": ("game_id", "player_id"),
    "game_goalie_stats": ("id",),
    "game_plays": ("id",),
    "game_predictions": ("id",),
    "game_skater_advanced_stats": ("game_id", "player_id"),
    "game_skater_stats": ("id",),
    "game_team_stats": ("id",),
    "goalie_form_snapshots": ("player_id", "as_of_date"),
    "model_game_features": ("game_id",),
    "playoff_series": ("id",),
    "team_form_snapshots": ("team_id", "as_of_date"),
    "team_standings": ("id",),
}


def _with_total_order(table, query):
    keys = PAGE_ORDER.get(table)
    if keys is None:
        raise KeyError(f"fetch_all: add {table!r}'s unique key to db.PAGE_ORDER "
                       "(paging without one returns duplicate and missing rows)")
    request = getattr(query, "request", None)
    if request is None:  # test doubles
        return query
    existing = request.params.get("order", "")
    ordered = {part.split(".")[0] for part in existing.split(",") if part}
    for key in keys:
        if key not in ordered:
            query = query.order(key)
    return query


def fetch_all(table, query):
    """Fetch all rows from a table using pagination, in a total order so every
    row comes back exactly once (see PAGE_ORDER)."""
    query = _with_total_order(table, query)
    all_rows = []
    page_size = 1000
    offset = 0
    while True:
        res = query.range(offset, offset + page_size - 1).execute()
        rows = res.data
        all_rows.extend(rows)
        if len(rows) < page_size:
            break
        offset += page_size
    return all_rows


def upsert_rows(table, rows, on_conflict=None):
    """Upsert rows into a Supabase table."""
    if not rows:
        return None
    query = supabase.table(table).upsert(rows, on_conflict=on_conflict)
    return query.execute()