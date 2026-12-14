"""Tests for the AVA CLI: time parsing, every daily-life skill, and the learning brain.

    python -m pytest tests/test_ava.py      (or: python tests/test_ava.py)
"""
import io
import os
import sys
import tempfile
from contextlib import redirect_stdout
from datetime import datetime, date, timedelta
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ava.timeparse import parse_duration, parse_when  # noqa: E402
from ava.storage import Store  # noqa: E402
from ava.skills import Skills  # noqa: E402

NOW = datetime(2026, 12, 14, 14, 0)  # a Monday, 2 pm


def make_skills():
    tmp = tempfile.mkdtemp()
    out = []
    return Skills(Store(Path(tmp) / "data.json"), out=lambda *a: out.append(" ".join(map(str, a)))), out


def test_parse_duration():
    assert parse_duration("25 minutes") == 1500
    assert parse_duration("1h 30m") == 5400
    assert parse_duration("half an hour") == 1800
    assert parse_duration("an hour") == 3600
    assert parse_duration("nothing here") is None


def test_parse_when():
    when, rest = parse_when("remind me in 20 minutes to drink water", NOW)
    assert when == NOW + timedelta(minutes=20) and rest == "remind me to drink water"
    when, rest = parse_when("call mom at 6pm", NOW)
    assert when == datetime(2026, 12, 14, 18, 0) and rest == "call mom"
    assert parse_when("call mom at 6", NOW)[0] == datetime(2026, 12, 14, 18, 0)  # bare 6 -> 6 pm
    assert parse_when("standup at 9am", NOW)[0] == datetime(2026, 12, 15, 9, 0)  # passed today -> tomorrow
    assert parse_when("submit form tomorrow at 9:30", NOW)[0] == datetime(2026, 12, 15, 9, 30)
    assert parse_when("pay rent on friday", NOW)[0] == datetime(2026, 12, 18, 9, 0)
    assert parse_when("trip on 2027-01-05 at 07:15", NOW)[0] == datetime(2027, 1, 5, 7, 15)
    assert parse_when("party on dec 20", NOW)[0] == datetime(2026, 12, 20, 9, 0)
    assert parse_when("tonight back up laptop", NOW)[0] == datetime(2026, 12, 14, 20, 0)
    assert parse_when("just some words", NOW) == (None, "just some words")


def test_todos():
    sk, out = make_skills()
    assert sk.todo_add("todo buy milk")
    sk.todo_add("add pick up dry cleaning to my todo list")
    sk.todo_add("i need to renew passport add it to my list")
    texts = [t["text"] for t in sk.store.items("todos")]
    assert texts == ["buy milk", "pick up dry cleaning", "renew passport"]
    sk.todo_done("done 2")
    sk.todo_done("i finished the milk")
    assert [t["text"] for t in sk._open_todos()] == ["renew passport"]


def test_reminders_and_due():
    sk, out = make_skills()
    assert sk.remind_add("remind me to call mom at 6pm")
    assert sk.store.items("reminders")[0]["text"] == "call mom"
    sk.store.items("reminders")[0]["due"] = (datetime.now() - timedelta(minutes=1)).isoformat(timespec="minutes")
    assert [r["text"] for r in sk.due_reminders()] == ["call mom"]
    assert sk.due_reminders() == []  # notified only once
    assert sk.remind_add("remind me to do something") is None  # no time, not interactive


def test_notes_search():
    sk, out = make_skills()
    sk.note_add("note the gate code is 4521")
    sk.note_add("remember that the spare key is under the mat")
    assert [n["text"] for n in sk.store.items("notes")] == ["the gate code is 4521", "the spare key is under the mat"]
    out.clear()
    sk.note_list("find my note about the key")
    assert len(out) == 1 and "spare key" in out[0]


def test_expenses():
    sk, out = make_skills()
    sk.expense_add("spent 250 on groceries")
    sk.expense_add("taxi cost me 300")
    sk.expense_add("paid 40.5 for uber")
    cats = [(e["amount"], e["category"]) for e in sk.store.items("expenses")]
    assert cats == [(250.0, "groceries"), (300.0, "taxi"), (40.5, "uber")]
    out.clear()
    sk.expense_report("how much did i spend this month")
    assert out[0].startswith("Spent 590.50 this month")


def test_habits_and_streaks():
    sk, out = make_skills()
    sk.habit_log("habit add water")
    sk.store.habits["water"] = [(date.today() - timedelta(days=d)).isoformat() for d in (1, 2)]
    sk.habit_log("i drank water")
    assert sk._streak(sk.store.habits["water"]) == 3
    sk.habit_log("i meditated")  # unknown habit -> starts tracking it
    assert "meditated" in sk.store.habits


def test_calculator():
    sk, out = make_skills()
    for text, expected in [("calc 18% of 64", "11.52"), ("what is (12 + 8) * 3", "60"),
                           ("square root of 144", "12"), ("2 to the power of 10", "1,024"),
                           ("what's 12 times 7", "84"), ("divide 7500 by 3", "2,500")]:
        out.clear()
        sk.calc(text)
        assert out[0].endswith("= " + expected), (text, out)
    out.clear()
    sk.calc("__import__('os').system('echo hi')")
    assert "couldn't" in out[0]


def test_brain_learns_and_teaches():
    """Pretrained weights load, a correction is learned instantly, and a taught skill is recognised."""
    from ava.brain import Brain

    brain = Brain(Path(tempfile.mkdtemp())).load()
    assert brain.predict("remind me to call mom at 6pm").intent == "remind_add"
    assert brain.predict("spent 40 on lunch").intent == "expense_add"

    phrase = "zorp the flimflam"
    brain.correct(phrase, "todo_list")
    assert brain.predict(phrase).intent == "todo_list"
    assert brain.predict("please zorp the flimflam now").intent == "todo_list"  # generalises via fast weights

    brain.teach("open_music", "echo music", ["play some music", "start my playlist"])
    assert brain.predict("play some music").intent == "open_music"
    assert brain.pending() >= 1


def test_cli_keyword_commands(monkeypatch=None):
    from ava import cli

    os.environ["AVA_HOME"] = tempfile.mkdtemp()
    buf = io.StringIO()
    with redirect_stdout(buf):
        assert cli.main(["todo", "water", "the", "plants"]) == 0
        assert cli.main(["todos"]) == 0
        assert cli.main(["undo"]) == 0
        assert cli.main(["todos"]) == 0
    text = buf.getvalue()
    assert "1. water the plants" in text and "Undone" in text and "empty" in text


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"[PASS] {name}")
