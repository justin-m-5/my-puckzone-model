import datetime

import pandas as pd

from scripts.predict import slate


def _starts(rows):
    """rows: [(date, player_id)] for team 1, one start per game."""
    return pd.DataFrame([
        {"game_id": i, "player_id": pid, "team_id": 1, "date": d}
        for i, (d, pid) in enumerate(rows)
    ])


def _book(rows, as_of):
    book = slate.GoalieBook.__new__(slate.GoalieBook)
    book.prior = _starts(rows)
    book.prior = book.prior[book.prior["date"] < as_of]
    book.names = {}
    book.current_team = {}
    return book


def test_auto_pick_prefers_workhorse_over_most_recent():
    d = datetime.date(2026, 12, 1)
    rows = [(d + datetime.timedelta(days=2 * i), 100) for i in range(8)]
    rows.append((d + datetime.timedelta(days=16), 200))  # backup got the last start
    book = _book(rows, d + datetime.timedelta(days=18))
    assert book.auto_pick(1, d + datetime.timedelta(days=18)) == 100


def test_auto_pick_starts_backup_on_back_to_back():
    d = datetime.date(2026, 12, 1)
    rows = [(d + datetime.timedelta(days=2 * i), 200 if i % 4 == 0 else 100) for i in range(10)]
    last = d + datetime.timedelta(days=18)
    assert rows[-1] == (last, 100)
    assert _book(rows, last + datetime.timedelta(days=1)).auto_pick(1, last + datetime.timedelta(days=1)) == 200
    # with a day of rest the starter goes again
    assert _book(rows, last + datetime.timedelta(days=2)).auto_pick(1, last + datetime.timedelta(days=2)) == 100


def test_auto_pick_without_history_is_none():
    book = _book([(datetime.date(2026, 12, 1), 100)], datetime.date(2026, 12, 1))
    assert book.auto_pick(1, datetime.date(2026, 12, 1)) is None


def test_team_options_lists_auto_pick_first():
    d = datetime.date(2026, 12, 1)
    rows = [(d + datetime.timedelta(days=2 * i), 100) for i in range(8)]
    rows.append((d + datetime.timedelta(days=16), 200))
    game_day = d + datetime.timedelta(days=18)
    options = _book(rows, game_day).team_options(1, game_day)
    assert [pid for pid, _, _ in options] == [100, 200]


def test_override_beats_auto_and_skips_prompt(monkeypatch):
    d = datetime.date(2026, 12, 1)
    book = _book([(d, 100)], d + datetime.timedelta(days=3))
    monkeypatch.setattr("builtins.input", lambda prompt="": (_ for _ in ()).throw(AssertionError("prompted")))
    pid, source = slate.choose_goalie(book, {(5, 1): 300}, 5, 1, "NJD", "Home",
                                      d + datetime.timedelta(days=3), auto_mode=False)
    assert (pid, source) == (300, "override")


def test_auto_mode_never_prompts(monkeypatch):
    d = datetime.date(2026, 12, 1)
    book = _book([(d, 100)], d + datetime.timedelta(days=3))
    monkeypatch.setattr("builtins.input", lambda prompt="": (_ for _ in ()).throw(AssertionError("prompted")))
    assert slate.choose_goalie(book, {}, 5, 1, "NJD", "Home",
                               d + datetime.timedelta(days=3), auto_mode=True) == (100, "auto")
