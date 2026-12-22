# scripts/predict/slate.py

"""
Predict a whole day's slate in one sitting, then publish after review.

For each game you pick the starting goalies (Enter = auto), every prediction is
shown in one table, and nothing is written to public.game_predictions until you
confirm. Re-running a game overwrites its prediction (upsert on game_id), so you
can redo one after a late goalie change with --game-id.

Auto goalie: the team's starts over its last 20 games, weighted toward recent
ones, top goalie wins; on the second night of a back-to-back, if that goalie
started last night, the next one up starts instead. Backtested on 2022-23 to
2025-26 it picks the real starter 65% of the time (79% on back-to-backs), vs
41% for "most recent starter".

Goalies set in public.goalie_overrides (the app's admin page) always win over
auto and over the prompt.

--auto runs with no prompts and publishes straight away (the scheduled GitHub
workflow). It skips games that already started, and games that already have a
prediction unless --redo or --game-id is given.

Betting lines are fetched once per run, and only for games that don't have
lines saved yet, so re-running a game never spends Odds API credits.

Usage:
    PYTHONPATH=. python3 -m scripts.predict.slate                     # today
    PYTHONPATH=. python3 -m scripts.predict.slate --date 2026-10-01
    PYTHONPATH=. python3 -m scripts.predict.slate --game-id 2026020003
    PYTHONPATH=. python3 -m scripts.predict.slate --auto              # no prompts
"""

import argparse
import datetime

import numpy as np
import pandas as pd

from db import fetch_all, supabase
from features.pipeline import DataContext
from scripts.predict import players
from scripts.predict.odds import OddsUnavailable, lines_for_games
from scripts.predict.run import (
    GAME_SELECT_FIELDS,
    TEAM_BY_ID,
    compute_prediction,
    fetch_game_by_id,
    load_payloads,
    parse_game_date,
    persist_prediction,
    resolve_team_display,
)

REGULAR_SEASON_GAME_TYPE = 2
PLAYOFF_GAME_TYPE = 3
GOALIE_CHOICES = 3
AUTO_WINDOW = 20      # team games looked back over for the auto goalie
AUTO_DECAY = 0.9      # weight per game back (most recent start = 1.0)
NOT_STARTED = ("FUT", "PRE")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Predict and publish a day's NHL slate.")
    parser.add_argument("--date", type=datetime.date.fromisoformat, default=None,
                        help="Slate date (YYYY-MM-DD). Defaults to today.")
    parser.add_argument("--game-id", type=int, action="append", default=None,
                        help="Only these games (repeatable).")
    parser.add_argument("--auto", action="store_true",
                        help="No prompts: auto/override goalies, publish without confirming.")
    parser.add_argument("--redo", action="store_true",
                        help="With --auto, also re-predict games that already have a prediction.")
    return parser.parse_args(argv)


def fetch_slate(target_date, game_ids=None):
    if game_ids:
        games = [fetch_game_by_id(gid) for gid in game_ids]
        return [g for g in games if g is not None]
    query = (
        supabase.table("games")
        .select(GAME_SELECT_FIELDS)
        .eq("date", target_date.isoformat())
        .in_("game_type", [REGULAR_SEASON_GAME_TYPE, PLAYOFF_GAME_TYPE])
        .order("id")
    )
    return fetch_all("games", query)


def fetch_player_names(player_ids):
    names = {}
    ids = [int(p) for p in player_ids]
    for i in range(0, len(ids), 200):
        rows = (
            supabase.table("players").select("id,first_name,last_name")
            .in_("id", ids[i:i + 200]).execute().data or []
        )
        for r in rows:
            names[r["id"]] = f"{r.get('first_name') or ''} {r.get('last_name') or ''}".strip()
    return names


class GoalieBook:
    """Goalie lookups for the prompts, built once from the loaded DataContext."""

    def __init__(self, goalie_df, as_of_date):
        self.prior = goalie_df[pd.to_datetime(goalie_df["date"]) < pd.Timestamp(as_of_date)]
        self.names = fetch_player_names(self.prior["player_id"].unique())
        last = self.prior.sort_values("date").groupby("player_id").tail(1)
        # player_id -> team of their most recent start
        self.current_team = dict(zip(last["player_id"], last["team_id"]))

    def name(self, player_id):
        return self.names.get(int(player_id)) or f"ID {player_id}"

    def auto_pick(self, team_id, game_date):
        """Likeliest starter (see module docstring), or None with no prior starts."""
        rows = (self.prior[self.prior["team_id"] == team_id]
                .sort_values("date").drop_duplicates("game_id", keep="last"))
        if rows.empty:
            return None
        recent = rows.tail(AUTO_WINDOW)
        weights = AUTO_DECAY ** np.arange(len(recent))[::-1]
        score = (pd.Series(weights, index=recent.index).groupby(recent["player_id"]).sum()
                 .sort_values(ascending=False, kind="stable"))
        top = int(score.index[0])
        last = recent.iloc[-1]
        back_to_back = (pd.Timestamp(game_date) - pd.Timestamp(last["date"]).normalize()).days == 1
        if back_to_back and int(last["player_id"]) == top and len(score) > 1:
            return int(score.index[1])
        return top

    def team_options(self, team_id, game_date):
        """Recent starters for this team, auto pick first, then most recent:
        [(player_id, last_date, starts)]."""
        rows = self.prior[self.prior["team_id"] == team_id]
        if rows.empty:
            return []
        grouped = rows.groupby("player_id").agg(last=("date", "max"), starts=("date", "size"))
        grouped = grouped.sort_values("last", ascending=False)
        auto = self.auto_pick(team_id, game_date)
        order = [auto] + [pid for pid in grouped.index if pid != auto]
        grouped = grouped.loc[order].head(GOALIE_CHOICES)
        return [(int(pid), pd.Timestamp(r["last"]).date(), int(r["starts"])) for pid, r in grouped.iterrows()]

    def search(self, text):
        text = text.lower()
        return [pid for pid, n in self.names.items() if text in n.lower()]


def team_abbr(team_id):
    team = TEAM_BY_ID.get(int(team_id))
    return team["abbr"] if team else str(team_id)


def confirm_goalie(book, pid, team_id, abbr):
    last_team = book.current_team.get(pid)
    if last_team is not None and int(last_team) != int(team_id):
        print(f"    Note: {book.name(pid)} is new to {abbr} (last started for {team_abbr(last_team)}).")
    return pid


def pick_goalie(book, team_id, abbr, label, game_date):
    options = book.team_options(team_id, game_date)
    print(f"\n  {label} goalie ({abbr}):")
    for i, (pid, last, starts) in enumerate(options, 1):
        auto = "  ← auto" if i == 1 else ""
        print(f"    {i}) {book.name(pid):<24} last start {last}  ({starts} starts){auto}")
    if not options:
        print("    (no prior starts for this team — auto falls back to league average)")

    while True:
        raw = input("    Enter=auto, number, player id, or name search: ").strip()
        if raw == "":
            return options[0][0] if options else None
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return options[int(raw) - 1][0]
        if raw.isdigit():
            pid = int(raw)
            if pid in book.names or pid in book.current_team:
                return confirm_goalie(book, pid, team_id, abbr)
            print(f"    No prior starts found for id {pid}.")
            continue
        matches = book.search(raw)
        if len(matches) == 1:
            pid = matches[0]
            print(f"    → {book.name(pid)}")
            return confirm_goalie(book, pid, team_id, abbr)
        if not matches:
            print(f"    No goalie matching '{raw}'.")
            continue
        for pid in matches[:8]:
            print(f"      {pid}  {book.name(pid)}")
        print("    Several matches — enter the player id.")


def fetch_goalie_overrides(game_ids):
    """{(game_id, team_id): goalie_id} from public.goalie_overrides (set in the app)."""
    if not game_ids:
        return {}
    try:
        rows = (supabase.table("goalie_overrides").select("game_id,team_id,goalie_id")
                .in_("game_id", list(game_ids)).execute().data or [])
    except Exception as exc:
        print(f"Note: couldn't read goalie_overrides ({str(exc)[:120]}); using auto goalies.")
        return {}
    return {(int(r["game_id"]), int(r["team_id"])): int(r["goalie_id"]) for r in rows}


def fetch_published(game_ids):
    """{game_id: has_lines} for games that already have a prediction."""
    if not game_ids:
        return {}
    rows = (supabase.table("game_predictions").select("game_id,odds_fetched_at")
            .in_("game_id", list(game_ids)).execute().data or [])
    return {int(r["game_id"]): r.get("odds_fetched_at") is not None for r in rows}


def season_for(game_date):
    y = game_date.year
    return int(f"{y}{y + 1}") if game_date.month >= 10 else int(f"{y - 1}{y}")


def opening_note(standings, team_id, abbr, game_date):
    """Mirror of the pipeline's prior-season standings fallback, for display."""
    season = season_for(game_date)
    rows = standings[
        (standings["team_id"] == team_id)
        & (standings["season_id"] == season)
        & (standings["as_of_date"] < game_date)
    ]
    if rows.empty or rows.sort_values("as_of_date").iloc[-1]["games_played"] == 0:
        start = season // 10000
        print(f"  Note: {abbr} hasn't played in {start}-{str(start + 1)[2:]} yet; "
              f"using {start - 1}-{str(start)[2:]} final standings.")


def choose_goalie(book, overrides, game_id, team_id, abbr, label, game_date, auto_mode):
    """Returns (goalie_id, source) with source "override", "auto" or "picked"."""
    override = overrides.get((game_id, team_id))
    if override is not None:
        print(f"\n  {label} goalie ({abbr}): {book.name(override)}  ← override")
        return override, "override"
    auto = book.auto_pick(team_id, game_date)
    if auto_mode:
        return auto, "auto"
    pid = pick_goalie(book, team_id, abbr, label, game_date)
    return pid, "auto" if pid == auto else "picked"


def build_inputs(game, book, standings, overrides=None, auto_mode=False):
    game_type = int(game.get("game_type") or REGULAR_SEASON_GAME_TYPE)
    home_team_id = int(game["home_team_id"])
    away_team_id = int(game["away_team_id"])
    home_name, home_abbr = resolve_team_display(home_team_id)
    away_name, away_abbr = resolve_team_display(away_team_id)

    game_date = parse_game_date(game["date"])
    print(f"\n{'─' * 60}\n  {game['id']}  {away_abbr} @ {home_abbr}")
    opening_note(standings, home_team_id, home_abbr, game_date)
    opening_note(standings, away_team_id, away_abbr, game_date)
    overrides = overrides or {}
    game_id = int(game["id"])
    home_goalie_id, home_source = choose_goalie(
        book, overrides, game_id, home_team_id, home_abbr, "Home", game_date, auto_mode)
    away_goalie_id, away_source = choose_goalie(
        book, overrides, game_id, away_team_id, away_abbr, "Away", game_date, auto_mode)

    return {
        "game_id": int(game["id"]),
        "game_date": game_date,
        "game_type": game_type,
        "game_type_label": "playoffs" if game_type == PLAYOFF_GAME_TYPE else "regular",
        "is_playoff": game_type == PLAYOFF_GAME_TYPE,
        "home_team_id": home_team_id,
        "away_team_id": away_team_id,
        "home_name": home_name,
        "away_name": away_name,
        "home_abbr": home_abbr,
        "away_abbr": away_abbr,
        "home_goalie_id": home_goalie_id,
        "away_goalie_id": away_goalie_id,
        "home_goalie_source": home_source,
        "away_goalie_source": away_source,
    }


def goalie_label(book, inputs, side):
    pid = inputs[f"{side}_goalie_id"]
    if pid is None:
        return "league avg"
    source = inputs.get(f"{side}_goalie_source")
    return f"{book.name(pid)} ({source})" if source in ("auto", "override") else book.name(pid)


def print_slate(entries, book):
    print(f"\n{'=' * 96}")
    print(f"  {'Game':<11}{'Matchup':<12}{'Home win':>9}{'Away win':>10}  {'Score':<14}{'Pick':<6}Goalies (home / away)")
    print(f"{'-' * 96}")
    for i, (inputs, result, _) in enumerate(entries, 1):
        score = f"{inputs['home_abbr']} {result['home_gf']:.1f}-{result['away_gf']:.1f}"
        pick = inputs["home_abbr"] if result["winner_team_id"] == inputs["home_team_id"] else inputs["away_abbr"]
        matchup = f"{inputs['away_abbr']} @ {inputs['home_abbr']}"
        goalies = f"{goalie_label(book, inputs, 'home')} / {goalie_label(book, inputs, 'away')}"
        print(f"  {inputs['game_id']:<11}{matchup:<12}{result['home_prob'] * 100:>8.1f}%"
              f"{result['away_prob'] * 100:>9.1f}%  {score:<14}{pick:<6}{goalies}")
    print(f"{'=' * 96}")


def slate(argv=None):
    args = parse_args(argv)
    target_date = args.date or datetime.date.today()

    games = fetch_slate(target_date, args.game_id)
    if not games:
        print(f"No games found for {target_date}.")
        # A day off is normal for the scheduled run; asking for one is not.
        return 0 if args.auto and not args.game_id else 1
    print(f"{len(games)} game(s) for {games[0]['date'] if args.game_id else target_date}")

    published = fetch_published([g["id"] for g in games])
    if args.auto:
        started = [g["id"] for g in games if (g.get("game_state") or "FUT") not in NOT_STARTED]
        done = [] if (args.redo or args.game_id) else [g["id"] for g in games if g["id"] in published]
        if started:
            print(f"Skipping {len(started)} game(s) already started: {', '.join(map(str, started))}")
        if done:
            print(f"Skipping {len(done)} game(s) already predicted (use --redo): {', '.join(map(str, done))}")
        games = [g for g in games if g["id"] not in started and g["id"] not in done]
        if not games:
            print("Nothing to predict.")
            return 0

    print("Loading data from Supabase (once for the whole slate)...")
    ctx = DataContext.from_supabase()
    book = GoalieBook(ctx.goalie_df, parse_game_date(games[0]["date"]))
    overrides = fetch_goalie_overrides([g["id"] for g in games])

    payloads = {}
    entries = []
    skipped = []
    for game in games:
        inputs = build_inputs(game, book, ctx.standings, overrides, args.auto)
        is_playoff = inputs["is_playoff"]
        if is_playoff not in payloads:
            payloads[is_playoff] = load_payloads(is_playoff)
        try:
            result, debug = compute_prediction(inputs, *payloads[is_playoff], ctx=ctx)
        except SystemExit:
            # build_prediction_row exits when standings are missing for a team.
            skipped.append(inputs["game_id"])
            print(f"  Skipping {inputs['game_id']}: not enough data to build features.")
            continue
        entries.append((inputs, result, debug))

    if not entries:
        print("\nNo predictions could be made.")
        return 1

    print_slate(entries, book)
    if skipped:
        print(f"  Skipped (no prediction): {', '.join(map(str, skipped))}")

    if not args.auto:
        answer = input(f"\nPublish {len(entries)} prediction(s) to the app? [y/N]: ").strip().lower()
        if answer != "y":
            print("Nothing published.")
            return 0

    # One Odds API call for the whole slate, only for games without saved
    # lines; the lines are saved with each prediction so the app never has to
    # fetch them. Games left out keep the lines saved earlier.
    lines = {}
    need_lines = [inputs for inputs, _, _ in entries if not published.get(inputs["game_id"])]
    if not need_lines:
        print("Odds: every game already has lines saved; no API call.")
    else:
        try:
            lines, remaining = lines_for_games(need_lines)
            print(f"Odds: lines for {len(lines)}/{len(need_lines)} game(s) (credits remaining: {remaining})")
        except OddsUnavailable as exc:
            print(f"Odds: skipped ({exc}); predictions publish without lines.")

    failed = 0
    for inputs, result, _ in entries:
        try:
            persist_prediction(inputs, result, lines.get(inputs["game_id"]))
            print(f"  published {inputs['game_id']}")
        except Exception as exc:
            failed += 1
            print(f"  FAILED {inputs['game_id']}: {exc}")
    print(f"\nDone — {len(entries) - failed} published, {failed} failed.")

    # Player projections use the goalies and expected goals just published.
    game_ids = [inputs["game_id"] for inputs, _, _ in entries]
    try:
        print("\nProjecting players...")
        n = players.run(target_date, game_ids, quiet=True)
        print(f"Players: saved {n} projections.")
    except Exception as exc:
        print(f"Players: skipped ({exc}). Re-run: PYTHONPATH=. python3 -m scripts.predict.players")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(slate())
