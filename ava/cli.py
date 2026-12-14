"""AVA command-line interface: `ava <anything in plain English>` or `ava` for chat mode."""
import json
import subprocess
import sys
import time

from . import __version__
from .intents import KEYWORDS, DESCRIPTIONS
from .skills import Skills, notify, HELP_TEXT
from .storage import Store, ava_home

META_COMMANDS = ("wrong", "teach", "skills", "forget", "sleep", "watch", "config", "status", "undo")


class Ava:
    def __init__(self, interactive: bool):
        self.home = ava_home()
        self.store = Store()
        self.interactive = interactive
        self.skills = Skills(self.store, out=print, ask=self._ask if interactive else None)
        self._brain = None
        self.last_path = self.home / "last.json"

    # ------------------------------------------------------------------ helpers
    def _ask(self, prompt):
        try:
            return input(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            return ""

    @property
    def brain(self):
        if self._brain is None:
            from .brain import Brain  # numpy + model load only when needed

            brain = Brain(self.home)
            if brain.needs_training():
                print("Setting up AVA's brain (one-time)...")
            self._brain = brain.load()
        return self._brain

    def intent_names(self):
        return list(DESCRIPTIONS) + list(self.brain.custom_skills())

    def describe(self, intent):
        if intent in DESCRIPTIONS:
            return DESCRIPTIONS[intent]
        if intent.startswith("("):
            return "show all skills"
        return f"run: {self.brain.command_for(intent)}"

    def show_due(self):
        for r in self.skills.due_reminders():
            print(f"⏰ Reminder: {r['text']}")

    # ------------------------------------------------------------------ core
    def run_intent(self, intent, text):
        handler = getattr(self.skills, intent, None)
        if handler is not None:
            return handler(text)
        command = self.brain.command_for(intent)
        if not command:
            print(f"I don't know how to do '{intent}' yet.")
            return None
        if self.store.config.get("confirm_commands", True):
            if not self.interactive:
                print(f"'{intent}' would run: {command}\nRun `ava` (chat mode) to confirm, or "
                      "`ava config confirm_commands off` to skip confirmation.")
                return None
            if self._ask(f"Run `{command}`? [Y/n] ").lower() not in ("", "y", "yes"):
                print("Cancelled.")
                return None
        subprocess.run(command, shell=True)
        return None

    def choose_intent(self, text, candidates=None):
        names = candidates or self.intent_names()
        for i, name in enumerate(names, 1):
            print(f"  {i:>2}. {name:<15} {self.describe(name)}")
        answer = self._ask("Pick a number (Enter to cancel): ")
        if answer.isdigit() and 1 <= int(answer) <= len(names):
            return names[int(answer) - 1]
        return None

    def handle(self, text):
        text = text.strip()
        if not text:
            return 0
        first = text.split()[0].lower()
        if first in KEYWORDS:
            intent, learned = KEYWORDS[first], False
        else:
            pred = self.brain.predict(text)
            intent, learned = pred.intent, True
            if pred.uncertain:
                options = [name for name, _ in pred.alternatives]
                if not self.interactive:
                    guesses = ", ".join(f"{n} ({p:.0%})" for n, p in pred.alternatives)
                    print(f"I'm not sure what you meant. My guesses: {guesses}.\n"
                          f"Run `ava` to pick one (I'll learn it), or start with a keyword like `ava todo ...`.")
                    return 1
                print("I'm not sure what you meant. Is it one of these?")
                intent = self.choose_intent(text, options + ["(something else)"])
                if intent == "(something else)":
                    intent = self.choose_intent(text)
                if intent is None:
                    print("Okay, never mind.")
                    return 1
                self.brain.correct(text, intent)
                print(f"(Learned: \"{text}\" → {intent})")
        undo = self.run_intent(intent, text)
        if undo or learned:  # remember it for `ava undo` / `ava wrong`; plain views don't overwrite that
            with open(self.last_path, "w", encoding="utf-8") as f:
                json.dump({"text": text, "intent": intent, "learned": learned, "undo": undo, "at": time.time()}, f)
        return 0

    # ------------------------------------------------------------------ meta commands
    def undo_last(self, last):
        undo = last.get("undo")
        if not undo:
            return False
        kind, key = undo
        if kind == "habit":
            days = self.store.habits.get(key, [])
            if days:
                days.pop()
                self.store.save()
            return True
        return self.store.remove(kind, key)

    def cmd_wrong(self, args):
        if not self.last_path.exists():
            print("Nothing to correct yet.")
            return 1
        with open(self.last_path, "r", encoding="utf-8") as f:
            last = json.load(f)
        if not last.get("learned"):
            print(f"\"{last['text']}\" was a direct keyword command, so there's nothing for me to learn.")
            return 1
        print(f"Last time, I took \"{last['text']}\" as: {last['intent']}. What did you mean?")
        intent = args[0] if args and args[0] in self.intent_names() else (self.choose_intent(last["text"]) if self.interactive else None)
        if intent is None:
            print("Usage: ava wrong <skill>   (skills: " + ", ".join(self.intent_names()) + ")")
            return 1
        if self.undo_last(last):
            print("(Undid what I did by mistake.)")
        self.brain.correct(last["text"], intent)
        print(f"Got it — learned \"{last['text']}\" → {intent}. Doing that now:")
        self.run_intent(intent, last["text"])
        last.update({"intent": intent, "undo": None})
        with open(self.last_path, "w", encoding="utf-8") as f:
            json.dump(last, f)
        return 0

    def cmd_teach(self, args):
        if len(args) < 3:
            print('Usage: ava teach NAME "COMMAND" "example phrase" ["another phrase" ...]\n'
                  'Example: ava teach open_mail "start https://mail.google.com" "open my email" "check my inbox"')
            return 1
        name, command, examples = args[0].lower(), args[1], args[2:]
        if name in DESCRIPTIONS:
            print(f"'{name}' is a built-in skill; pick another name.")
            return 1
        self.brain.teach(name, command, examples)
        print(f"Learned new skill '{name}' (runs: {command}) from {len(examples)} example(s). "
              "It works right away; `ava sleep` makes it permanent in the weights.")
        return 0

    def cmd_skills(self, args):
        custom = self.brain.custom_skills()
        print("Built-in: " + ", ".join(DESCRIPTIONS))
        if not custom:
            print("Taught: none yet (see: ava teach)")
        for name, sk in custom.items():
            print(f"  {name}: runs `{sk['command']}` — e.g. \"{sk['examples'][0]}\"")
        return 0

    def cmd_forget(self, args):
        if not args:
            print("Usage: ava forget NAME")
            return 1
        print("Forgetting and re-consolidating...")
        if self.brain.forget(args[0].lower()):
            print(f"Forgot skill '{args[0]}'.")
            return 0
        print(f"No taught skill called '{args[0]}'.")
        return 1

    def cmd_sleep(self, args):
        print("Sleeping: consolidating everything I've learned into my weights...")
        t0 = time.time()
        report = self.brain.sleep()
        print(f"Done in {time.time() - t0:.1f}s — {report['intents']} skills, {report['lessons']} personal lessons consolidated.")
        return 0

    def cmd_watch(self, args):
        print("AVA is watching your reminders (Ctrl+C to stop)...")
        try:
            while True:
                self.store = Store()  # pick up reminders added from other terminals
                self.skills.store = self.store
                for r in self.skills.due_reminders():
                    print(f"[{time.strftime('%H:%M')}] ⏰ {r['text']}")
                    notify("AVA reminder", r["text"])
                time.sleep(20)
        except KeyboardInterrupt:
            print("\nStopped watching.")
        return 0

    def cmd_config(self, args):
        cfg = self.store.config
        if len(args) < 2:
            print("Settings: " + (", ".join(f"{k}={v}" for k, v in cfg.items()) or "none"))
            print("Usage: ava config name|city|currency|confirm_commands VALUE")
            return 0
        key, value = args[0].lower(), " ".join(args[1:])
        cfg[key] = (value.lower() not in ("off", "false", "no", "0")) if key == "confirm_commands" else value
        self.store.save()
        print(f"Set {key} = {cfg[key]}")
        return 0

    def cmd_status(self, args):
        s = self.store
        print(f"AVA {__version__} · data in {self.home}")
        print(f"  todos open: {sum(not t['done'] for t in s.items('todos'))} · reminders: {len(s.items('reminders'))} · "
              f"notes: {len(s.items('notes'))} · expenses: {len(s.items('expenses'))} · habits: {len(s.habits)}")
        b = self.brain
        print(f"  brain: {b.engine.registry.num_classes} skills · {len(b.custom_skills())} taught · "
              f"{b.pending()} lesson(s) waiting for `ava sleep`")
        return 0

    def cmd_undo(self, args):
        if self.last_path.exists():
            with open(self.last_path, "r", encoding="utf-8") as f:
                last = json.load(f)
            if self.undo_last(last):
                last["undo"] = None
                with open(self.last_path, "w", encoding="utf-8") as f:
                    json.dump(last, f)
                print(f"Undone: {last['text']}")
                return 0
        print("Nothing to undo.")
        return 1

    # ------------------------------------------------------------------ chat mode
    def repl(self):
        name = self.store.config.get("name")
        print(f"AVA {__version__} — your offline, self-learning assistant. Type /help, or just talk. /quit to exit.")
        if name is None:
            print("(Tip: tell me your name with `/config name <you>`)")
        self.show_due()
        self.skills.briefing()
        while True:
            try:
                line = input("\nyou › ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not line:
                continue
            self.show_due()
            if line.startswith("/"):
                parts = split_args(line[1:])
                cmd, args = (parts[0].lower(), parts[1:]) if parts else ("", [])
                if cmd in ("quit", "exit", "q"):
                    break
                if cmd == "help":
                    print(HELP_TEXT)
                elif cmd in META_COMMANDS:
                    getattr(self, f"cmd_{cmd}")(args)
                else:
                    print("Unknown command. Try /help")
                continue
            self.handle(line)
        pending = self._brain.pending() if self._brain else 0
        if pending:
            print(f"You taught me {pending} thing(s) today. Run `ava sleep` to make them permanent.")
        print("Bye!")
        return 0


def split_args(text):
    import shlex

    try:
        return shlex.split(text, posix=True)
    except ValueError:
        return text.split()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if argv and argv[0] in ("-h", "--help"):
        print("usage: ava [anything in plain English] | ava <command>\n")
        print(HELP_TEXT)
        return 0
    if argv and argv[0] in ("-V", "--version", "version"):
        print(f"AVA {__version__}")
        return 0
    app = Ava(interactive=sys.stdin.isatty())
    if not argv:
        return app.repl()
    app.show_due()
    cmd = argv[0].lower()
    if cmd in META_COMMANDS:
        return getattr(app, f"cmd_{cmd}")(argv[1:])
    return app.handle(" ".join(argv))


if __name__ == "__main__":
    sys.exit(main())
