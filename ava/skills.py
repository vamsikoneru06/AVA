"""AVA's daily-life skills. Each skill takes the raw text and does its own slot extraction."""
import ast
import math
import operator
import platform
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, date, timedelta

from .timeparse import parse_duration, parse_when, humanize

FILLER = set(
    "a an the my me i please can you could would to for on of in at with about is it its this that "
    "and so just some any all do did have has show list find search read look up what what's whats "
    "which how many much".split()
)


def _words(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def _strip(text, pattern):
    return re.sub(pattern, " ", text, flags=re.I).strip(" ,.:-")


def _similar(a, b):
    """Words match if one is a prefix of the other for >= min(4, shorter) letters (run~running)."""
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n >= min(4, len(a), len(b)) and n >= 3


def _overlap(query_words, text):
    words = _words(text)
    return sum(1 for q in query_words if any(_similar(q, w) for w in words))


def notify(title, message):
    """Best-effort desktop notification (Windows toast, macOS, Linux); always rings the bell."""
    print("\a", end="", flush=True)
    try:
        system = platform.system()
        if system == "Windows":
            t, m = title.replace("'", "''"), message.replace("'", "''")
            ps = (
                "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType=WindowsRuntime] > $null;"
                "$x=[Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent("
                "[Windows.UI.Notifications.ToastTemplateType]::ToastText02);"
                f"$e=$x.GetElementsByTagName('text');$e.Item(0).AppendChild($x.CreateTextNode('{t}'))>$null;"
                f"$e.Item(1).AppendChild($x.CreateTextNode('{m}'))>$null;"
                "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier("
                "'{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\\WindowsPowerShell\\v1.0\\powershell.exe')"
                ".Show([Windows.UI.Notifications.ToastNotification]::new($x))"
            )
            subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, timeout=15)
        elif system == "Darwin":
            script = f'display notification {message!r} with title {title!r}'.replace("'", '"')
            subprocess.run(["osascript", "-e", script], capture_output=True, timeout=10)
        else:
            subprocess.run(["notify-send", title, message], capture_output=True, timeout=10)
    except Exception:
        pass


class Skills:
    def __init__(self, store, out=print, ask=None):
        self.store = store
        self.out = out
        self.ask = ask  # callable(prompt) -> str, or None when not interactive

    def money(self, amount):
        cur = self.store.config.get("currency", "")
        return f"{cur}{amount:,.2f}".replace(".00", "")

    # ------------------------------------------------------------------ todos
    def _open_todos(self):
        return [t for t in self.store.items("todos") if not t["done"]]

    def todo_add(self, text):
        rest = _strip(text, r"^\s*(todos?|tasks?)\b")
        sub = rest.split(" ", 1)
        if not rest or sub[0].lower() in ("list", "ls", "show"):
            return self.todo_list(text)
        if sub[0].lower() in ("done", "finish", "complete"):
            return self.todo_done(sub[1] if len(sub) > 1 else "")
        if sub[0].lower() in ("rm", "remove", "delete", "del"):
            return self._todo_remove(sub[1] if len(sub) > 1 else "")
        task = _strip(text, r"\b(to|on|onto|in)\s+(my\s+|the\s+)?(to[\s-]?do|todo|task|tasks|todos)?\s*(list|tasks|todos)\b")
        task = _strip(task, r"\b(add|put)\s+it\b|\bi\s+(need|have)\s+to\b")
        task = _strip(task, r"^(please\s+|hey\s+|can you\s+)*(add|put|create|make)?\s*(a\s+)?(new\s+)?(task|todo|to[\s-]?do)?\s*(to\s+|:)?")
        task = re.sub(r"\s+", " ", task).strip(" ,.")
        if not task:
            self.out("What's the task? e.g. ava todo buy milk")
            return None
        item = self.store.add("todos", {"text": task, "done": False, "created": datetime.now().isoformat(timespec="seconds")})
        self.out(f"Added to your list: {task}  ({len(self._open_todos())} open)")
        return ("todos", item["id"])

    def todo_list(self, text=""):
        todos = self._open_todos()
        if not todos:
            self.out("Your todo list is empty. Nice.")
            return None
        self.out("Your todos:")
        for i, t in enumerate(todos, 1):
            self.out(f"  {i}. {t['text']}")
        return None

    def _pick_todo(self, text):
        todos = self._open_todos()
        if not todos:
            return None, todos
        m = re.search(r"\b(\d+)\b", text)
        if m and 1 <= int(m.group(1)) <= len(todos):
            return todos[int(m.group(1)) - 1], todos
        for word, idx in (("first", 0), ("second", 1), ("third", 2), ("last", -1)):
            if re.search(rf"\b{word}\b", text, re.I) and len(todos) >= (idx + 1 if idx >= 0 else 1):
                return todos[idx], todos
        noise = FILLER | set("mark marked as done finished finish complete completed check tick cross off remove task todo with "
                             "it's its i'm im".split())
        query = [w for w in _words(text) if w not in noise]
        scored = sorted(((_overlap(query, t["text"]), t) for t in todos), key=lambda x: -x[0])
        return (scored[0][1] if query and scored[0][0] > 0 else None), todos

    def todo_done(self, text):
        todo, todos = self._pick_todo(text)
        if not todos:
            self.out("You have no open todos.")
            return None
        if todo is None:
            self.out("Which one? Use its number from `ava todos`, e.g. ava done 2")
            return None
        todo["done"] = True
        todo["completed"] = datetime.now().isoformat(timespec="seconds")
        self.store.save()
        self.out(f"Done: {todo['text']}  ({len(todos) - 1} left)")
        return None

    def _todo_remove(self, text):
        todo, _ = self._pick_todo(text)
        if todo is None:
            self.out("Which one? e.g. ava todo rm 2")
            return None
        self.store.remove("todos", todo["id"])
        self.out(f"Removed: {todo['text']}")
        return None

    # ------------------------------------------------------------------ reminders
    def remind_add(self, text):
        sub = text.split()
        if len(sub) >= 2 and sub[0].lower() in ("reminder", "reminders") and sub[1].lower() in ("list", "ls"):
            return self.remind_list(text)
        if len(sub) >= 2 and sub[1].lower() in ("done", "rm", "remove", "delete", "cancel") and sub[0].lower().startswith("remind"):
            return self._remind_remove(" ".join(sub[2:]))
        when, rest = parse_when(text)
        msg = _strip(rest, r"^(please\s+|hey\s+)*(remind(er)?(\s+me)?|set\s+(a|an)\s+(alarm\s+)?reminder(\s+for)?|"
                           r"alert\s+me|ping\s+me|nudge\s+me|don'?t\s+let\s+me\s+forget)\s*(to|about|for|that|of)?\b")
        msg = re.sub(r"\s+", " ", msg).strip(" ,.") or "Reminder"
        if when is None and self.ask:
            answer = self.ask(f"When should I remind you to '{msg}'? (e.g. 'at 6pm', 'in 20 minutes', 'tomorrow 9am') ")
            when, _ = parse_when(answer or "")
        if when is None:
            self.out("I need a time, e.g. ava remind me to call mom at 6pm  /  in 20 minutes  /  tomorrow at 9")
            return None
        item = self.store.add("reminders", {"text": msg, "due": when.isoformat(timespec="minutes"), "notified": False})
        self.out(f"Okay, I'll remind you to {msg} — {humanize(when)}.")
        self.out("Tip: keep `ava watch` running to get a desktop notification when it's due.")
        return ("reminders", item["id"])

    def _upcoming(self):
        return sorted(self.store.items("reminders"), key=lambda r: r["due"])

    def remind_list(self, text=""):
        items = self._upcoming()
        if not items:
            self.out("No reminders set.")
            return None
        now = datetime.now()
        self.out("Reminders:")
        for i, r in enumerate(items, 1):
            due = datetime.fromisoformat(r["due"])
            flag = "  (overdue)" if due < now else ""
            self.out(f"  {i}. {r['text']} — {humanize(due, now)}{flag}")
        self.out("Clear one with: ava remind done <number>")
        return None

    def _remind_remove(self, text):
        items = self._upcoming()
        m = re.search(r"\d+", text)
        if not m or not 1 <= int(m.group()) <= len(items):
            self.out("Which reminder? Use its number from `ava reminders`.")
            return None
        r = items[int(m.group()) - 1]
        self.store.remove("reminders", r["id"])
        self.out(f"Cleared reminder: {r['text']}")
        return None

    def due_reminders(self, mark=True):
        now = datetime.now()
        due = [r for r in self.store.items("reminders")
               if not r.get("notified") and datetime.fromisoformat(r["due"]) <= now]
        if mark and due:
            for r in due:
                r["notified"] = True
            self.store.save()
        return due

    # ------------------------------------------------------------------ notes
    def note_add(self, text):
        note = _strip(text, r"^(please\s+)?(take|make|save|add|write)?\s*(a\s+)?(quick\s+)?(note|notes)?\s*"
                            r"(that|about|:|down)?\s*")
        note = _strip(note, r"^(write\s+(this\s+)?down|jot\s+down|remember\s+that|keep\s+in\s+mind\s+that|note\s+that)\b")
        if not note:
            return self.note_list(text)
        item = self.store.add("notes", {"text": note, "created": datetime.now().isoformat(timespec="seconds")})
        self.out(f"Noted: {note}")
        return ("notes", item["id"])

    def note_list(self, text=""):
        notes = self.store.items("notes")
        if not notes:
            self.out("No notes yet. Try: ava note the gate code is 4521")
            return None
        noise = FILLER | set("note notes wrote write down containing look lookup".split())
        query = [w for w in _words(text) if w not in noise]
        if query:
            hits = sorted(((_overlap(query, n["text"]), n) for n in notes), key=lambda x: -x[0])
            notes = [n for score, n in hits if score > 0]
            if not notes:
                self.out(f"No notes matching: {' '.join(query)}")
                return None
        else:
            notes = notes[-10:]
        for n in notes:
            self.out(f"  • {n['text']}  ({n['created'][:10]})")
        return None

    # ------------------------------------------------------------------ expenses
    def expense_add(self, text):
        m = re.search(r"(?:[$€£₹]|\brs\.?\s*|\binr\s*|\busd\s*)?(\d+(?:[.,]\d{1,2})?)", text, re.I)
        if not m:
            self.out("How much? e.g. ava spent 250 on groceries")
            return None
        amount = float(m.group(1).replace(",", "."))
        rest = text[: m.start()] + " " + text[m.end():]
        cat_m = re.search(r"\b(?:on|for)\s+([a-z][a-z'&-]*)", rest, re.I)
        noise = FILLER | set("spent spend paid pay log expense expenses bought buy cost costs was were track add "
                             "dollars dollar rupees rupee rs inr usd bucks euros".split())
        words = [w for w in _words(rest) if w not in noise and not w.isdigit()]
        category = (cat_m.group(1).lower() if cat_m and cat_m.group(1).lower() not in noise else (words[0] if words else "general"))
        item = self.store.add("expenses", {
            "amount": amount, "category": category, "text": " ".join(words) or category,
            "date": date.today().isoformat(),
        })
        month_total = sum(e["amount"] for e in self.store.items("expenses") if e["date"][:7] == date.today().isoformat()[:7])
        self.out(f"Logged {self.money(amount)} on {category}. This month: {self.money(month_total)}")
        return ("expenses", item["id"])

    def expense_report(self, text=""):
        today = date.today()
        low = text.lower()
        if "today" in low:
            start, label = today, "today"
        elif "week" in low:
            start, label = today - timedelta(days=today.weekday()), "this week"
        elif "year" in low:
            start, label = today.replace(month=1, day=1), "this year"
        elif re.search(r"\ball\b|ever|total", low):
            start, label = date.min, "all time"
        else:
            start, label = today.replace(day=1), "this month"
        items = [e for e in self.store.items("expenses") if date.fromisoformat(e["date"]) >= start]
        cats = {e["category"] for e in self.store.items("expenses")}
        wanted = [c for c in cats if re.search(rf"\b{re.escape(c)}\b", low)]
        if wanted:
            items = [e for e in items if e["category"] in wanted]
            label += f" on {', '.join(wanted)}"
        if not items:
            self.out(f"No expenses {label}.")
            return None
        total = sum(e["amount"] for e in items)
        self.out(f"Spent {self.money(total)} {label} ({len(items)} entries)")
        by_cat = {}
        for e in items:
            by_cat[e["category"]] = by_cat.get(e["category"], 0) + e["amount"]
        for cat, amt in sorted(by_cat.items(), key=lambda x: -x[1]):
            bar = "█" * max(1, round(20 * amt / total))
            self.out(f"  {cat:<14} {self.money(amt):>12}  {bar}")
        return None

    # ------------------------------------------------------------------ habits
    def _streak(self, days):
        done = set(days)
        d = date.today() if date.today().isoformat() in done else date.today() - timedelta(days=1)
        streak = 0
        while d.isoformat() in done:
            streak += 1
            d -= timedelta(days=1)
        return streak

    def habit_log(self, text):
        habits = self.store.habits
        words = text.split()
        verb = words[1].lower() if len(words) > 1 and words[0].lower() == "habit" else ""
        if verb in ("list", "ls", "status"):
            return self.habit_status(text)
        if verb in ("rm", "remove", "delete") and len(words) > 2:
            name = " ".join(words[2:]).lower()
            if habits.pop(name, None) is not None:
                self.store.save()
                self.out(f"Stopped tracking: {name}")
            else:
                self.out(f"No habit called '{name}'.")
            return None
        if verb in ("add", "new", "track") and len(words) > 2:
            name = " ".join(words[2:]).lower()
            habits.setdefault(name, [])
            self.store.save()
            self.out(f"Tracking new habit: {name}. Log it with e.g. ava habit {name}")
            return None
        noise = FILLER | set("habit habits log logged track tracked done did finished today morning evening "
                             "went go going practiced practice mark i've ive".split())
        query = [w for w in _words(text) if w not in noise and not w.isdigit()]
        match = max(habits, key=lambda h: _overlap(query, h), default=None)
        if match is None or _overlap(query, match) == 0:
            if not query:
                return self.habit_status(text)
            match = " ".join(query[:3])
            habits[match] = []
            self.out(f"Started tracking a new habit: {match}")
        today = date.today().isoformat()
        if today in habits[match]:
            self.out(f"Already logged '{match}' today. Streak: {self._streak(habits[match])} days")
            return None
        habits[match].append(today)
        self.store.save()
        self.out(f"Logged '{match}' for today. Streak: {self._streak(habits[match])} day(s)")
        return ("habit", match)

    def habit_status(self, text=""):
        habits = self.store.habits
        if not habits:
            self.out("No habits yet. Start one with: ava habit add water")
            return None
        today = date.today()
        self.out("Habits (last 7 days, oldest → today):")
        for name, days in habits.items():
            done = set(days)
            week = "".join("■" if (today - timedelta(days=i)).isoformat() in done else "·" for i in range(6, -1, -1))
            status = "done today" if today.isoformat() in done else "not yet today"
            self.out(f"  {name:<16} {week}  streak {self._streak(days):>3}  ({status})")
        return None

    # ------------------------------------------------------------------ timer
    def timer(self, text):
        secs = parse_duration(text) or (25 * 60 if re.search(r"pomodoro|focus", text, re.I) else None)
        if not secs:
            m = re.search(r"\b(\d+)\b", text)
            secs = int(m.group(1)) * 60 if m else None
        if not secs:
            self.out("How long? e.g. ava timer 10 minutes")
            return None
        label = _strip(re.sub(r"\d+(\.\d+)?\s*(seconds?|secs?|minutes?|mins?|hours?|hrs?|[smh])\b", " ", text, flags=re.I),
                       r"\b(set|start|begin|give me|a|an|timer|countdown|count down|for|minute|minutes|pomodoro|focus|session|mode)\b")
        label = re.sub(r"\s+", " ", label).strip() or "Timer"
        end = time.time() + secs
        self.out(f"{label}: {secs // 60} min {secs % 60} s — Ctrl+C to cancel")
        try:
            while True:
                left = int(round(end - time.time()))
                if left <= 0:
                    break
                sys.stdout.write(f"\r  {left // 3600:02d}:{left % 3600 // 60:02d}:{left % 60:02d} remaining ")
                sys.stdout.flush()
                time.sleep(min(1, max(end - time.time(), 0)))
        except KeyboardInterrupt:
            self.out("\nTimer cancelled.")
            return None
        self.out(f"\r  Time's up! {label}            ")
        notify("AVA timer", f"Time's up: {label}")
        return None

    # ------------------------------------------------------------------ calculator
    _OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
            ast.Pow: operator.pow, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv,
            ast.USub: operator.neg, ast.UAdd: operator.pos}

    def _eval(self, node):
        if isinstance(node, ast.Expression):
            return self._eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in self._OPS:
            left, right = self._eval(node.left), self._eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("exponent too large")
            return self._OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in self._OPS:
            return self._OPS[type(node.op)](self._eval(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "sqrt" and len(node.args) == 1:
            return math.sqrt(self._eval(node.args[0]))
        raise ValueError("unsupported expression")

    def calc(self, text):
        s = text.lower()
        for pat, rep in [
            (r"square root of\s*", "sqrt "), (r"(\d+(?:\.\d+)?)\s*squared", r"\1**2"),
            (r"to the power of|\^|power", "**"), (r"(\d)\s*(?:%|percent)\s*(?:tip\s+)?(?:of|on)\s*", r"\1/100*"),
            (r"(\d)\s*(?:%|percent)", r"\1/100"), (r"\bplus\b", "+"), (r"\bminus\b", "-"),
            (r"\btimes\b|\bmultiplied by\b|(?<=\d)\s*x\s*(?=\d)", "*"), (r"\bdivided by\b|\bover\b", "/"),
            (r"\bdivide\s+(\d+(?:\.\d+)?)\s+by\b", r"\1/"),
        ]:
            s = re.sub(pat, rep, s)
        s = re.sub(r"sqrt\s+(\d+(?:\.\d+)?)", r"sqrt(\1)", s)
        expr = "".join(re.findall(r"sqrt|\*\*|\d+(?:\.\d+)?|[+\-*/()%]", s))
        try:
            value = self._eval(ast.parse(expr, mode="eval"))
        except Exception:
            self.out("I couldn't read that as math. Try: ava calc (12 + 8) * 3")
            return None
        shown = f"{value:,.0f}" if float(value).is_integer() else f"{value:,.6g}"
        self.out(f"{expr} = {shown}")
        return None

    # ------------------------------------------------------------------ time & date
    def time_date(self, text):
        now = datetime.now()
        low = text.lower()
        if re.search(r"\b(until|till|til|before|to)\b", low) and re.search(r"\bdays?\b|\bhow long\b", low):
            if "christmas" in low or "xmas" in low:
                target = date(now.year, 12, 25)
                target = target if target >= now.date() else date(now.year + 1, 12, 25)
                name = "Christmas"
            elif "new year" in low:
                target, name = date(now.year + 1, 1, 1), "New Year"
            else:
                when, _ = parse_when(re.sub(r".*\b(until|till|til|before|to)\b", "", low))
                if when is None:
                    self.out("Until when? e.g. ava days until 2027-01-01")
                    return None
                target, name = when.date(), when.strftime("%a %d %b %Y")
            self.out(f"{(target - now.date()).days} days until {name}.")
            return None
        self.out(f"It's {now.strftime('%I:%M %p').lstrip('0')} on {now.strftime('%A, %d %B %Y')} "
                 f"(week {now.isocalendar()[1]}).")
        return None

    # ------------------------------------------------------------------ weather
    def weather(self, text):
        m = re.search(r"\b(?:in|for|at)\s+([a-z][a-z .'-]+)", text, re.I)
        city = m.group(1) if m else self.store.config.get("city", "")
        city = re.sub(r"\b(today|tomorrow|now|right now|outside|please|forecast|this week)\b", "", city, flags=re.I).strip()
        fmt = "%l: %C, %t (feels like %f), humidity %h, wind %w"
        url = f"https://wttr.in/{urllib.parse.quote(city)}?format={urllib.parse.quote(fmt)}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "curl/8 (ava-cli)"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                self.out(resp.read().decode("utf-8", "replace").strip())
        except Exception:
            self.out("Couldn't reach the weather service (are you offline?).")
        if not city:
            self.out("Tip: set your city once with: ava config city <name>")
        return None

    # ------------------------------------------------------------------ briefing & help
    def briefing(self, text=""):
        now = datetime.now()
        part = "morning" if now.hour < 12 else "afternoon" if now.hour < 17 else "evening"
        name = self.store.config.get("name")
        self.out(f"Good {part}{', ' + name if name else ''}! It's {now.strftime('%A, %d %B')}, "
                 f"{now.strftime('%I:%M %p').lstrip('0')}.")
        today = now.date()
        rem = [r for r in self._upcoming() if datetime.fromisoformat(r["due"]).date() <= today]
        if rem:
            self.out("\nReminders today / overdue:")
            for r in rem:
                self.out(f"  • {r['text']} — {humanize(datetime.fromisoformat(r['due']), now)}")
        todos = self._open_todos()
        if todos:
            self.out(f"\nOpen todos ({len(todos)}):")
            for i, t in enumerate(todos[:5], 1):
                self.out(f"  {i}. {t['text']}")
            if len(todos) > 5:
                self.out(f"  ... and {len(todos) - 5} more (ava todos)")
        left = [h for h, days in self.store.habits.items() if today.isoformat() not in days]
        if left:
            self.out(f"\nHabits still to do today: {', '.join(left)}")
        exp = self.store.items("expenses")
        spent_today = sum(e["amount"] for e in exp if e["date"] == today.isoformat())
        spent_month = sum(e["amount"] for e in exp if e["date"][:7] == today.isoformat()[:7])
        if exp:
            self.out(f"\nSpent today: {self.money(spent_today)} · this month: {self.money(spent_month)}")
        if not (rem or todos or left or exp):
            self.out("Nothing on your plate yet. Try: ava todo <task>  or  ava remind me to <x> at <time>")
        return None

    def help(self, text=""):
        self.out(HELP_TEXT)
        return None


HELP_TEXT = """AVA understands plain English. You can also start with a keyword for instant, exact commands.

  Daily briefing   ava today                       | good morning, what's my day look like
  Todos            ava todo buy milk               | ava todos · ava done 2 · ava todo rm 2
  Reminders        ava remind me to call mom at 6pm | in 20 minutes · tomorrow 9am · on friday
                   ava reminders · ava remind done 1 · ava watch (desktop notifications)
  Notes            ava note the gate code is 4521  | ava notes · ava notes gate
  Expenses         ava spent 250 on groceries      | ava expenses · expenses this week · on food
  Habits           ava habit add water · ava habit water · ava habits
  Timer            ava timer 25 minutes            | ava pomodoro
  Calculator       ava calc 18% of 64              | what is (12 + 8) * 3
  Time & weather   ava time · ava days until 2027-01-01 · ava weather in london

Learning (AVA updates her own neural weights — no cloud, no RAG):
  ava wrong                    she misunderstood: pick the right skill, she learns it instantly
  ava teach NAME "COMMAND" "example phrase" ["another phrase" ...]
                               teach a new skill that runs a command, e.g.
                               ava teach open_mail "start https://mail.google.com" "open my email"
  ava skills · ava forget NAME list / remove taught skills
  ava sleep                    consolidate everything learned into the model weights
  ava config name|city|currency VALUE    personalise AVA
  ava                          interactive chat mode"""
