"""Synthetic longitudinal personal-assistant dataset across 4 sequential life phases."""
import random

INTENT_NAMES = [
    "code_debug",          # 0 - Phase 1: Core Dev
    "git_workflow",        # 1 - Phase 1: Core Dev
    "gpu_benchmark",       # 2 - Phase 1: Core Dev
    "exam_revision",       # 3 - Phase 2: Academics
    "assignment_deadline", # 4 - Phase 2: Academics
    "lab_prep",            # 5 - Phase 2: Academics
    "flight_booking",      # 6 - Phase 3: Travel
    "train_status",        # 7 - Phase 3: Travel
    "local_commute",       # 8 - Phase 3: Travel
    "focus_mode",          # 9 - Phase 4: Personal Habits & Slang
    "quick_expense",       # 10 - Phase 4: Personal Habits & Slang
    "sleep_winddown",      # 11 - Phase 4: Personal Habits & Slang
]

TEMPLATES = {
    0: [
        "debug this python tensor shape mismatch error",
        "trace why my backprop gradient is exploding",
        "fix the numpy broadcasting bug in conv layer",
        "inspect stack trace for null pointer crash",
        "why is loss turning nan after ten epochs",
        "step through the forward pass matrix multiply",
        "find memory leak in my custom dataloader",
        "check why unit test failed on edge case",
    ],
    1: [
        "push latest commit to main branch on github",
        "create a new feature branch for lora module",
        "check git status and stage modified scripts",
        "resolve merge conflict in assistant py file",
        "revert last commit without losing local edits",
        "open pull request with updated benchmark logs",
        "squash last three commits before pushing",
        "tag release v1 point zero in git repo",
    ],
    2: [
        "measure vram usage on local gpu during training",
        "profile cuda kernel latency for matrix ops",
        "log throughput tokens per second on laptop gpu",
        "check gpu temperature and power draw right now",
        "benchmark batch size sixteen versus thirty two",
        "run memory bandwidth stress test on rtx card",
        "compare fp16 and fp32 training speed locally",
        "monitor vram fragmentation across epochs",
    ],
    3: [
        "quiz me on finite automata and regular languages",
        "summarize tcp congestion control for semester exam",
        "review past question papers for computer networks",
        "explain pumping lemma proof steps for test",
        "drill eight mark questions from unit three",
        "generate revision notes on routing protocols",
        "compare dfa and nfa conversion rules",
        "practice mcq questions on osi layer protocols",
    ],
    4: [
        "remind me when the networks lab report is due",
        "list all pending semester assignment deadlines",
        "add submission date for compiler design project",
        "check how many days left for viva evaluation",
        "schedule two hours tonight to finish assignment",
        "mark operating systems homework as submitted",
        "track remaining coursework tasks for this week",
        "set alert before portal upload window closes",
    ],
    5: [
        "prepare starter code for tomorrow practice lab",
        "check required software tools for network lab",
        "review socket programming syntax before lab",
        "verify wireshark packet capture steps for lab",
        "organize lab manual diagrams for submission",
        "test c program compilation before lab session",
        "list viva questions for tomorrow practical",
        "pack charger and lab record for morning class",
    ],
    6: [
        "find nonstop economy flight to rajahmundry",
        "check indigo window seat availability next friday",
        "compare student fare flights from chennai airport",
        "add zero cancellation protection to flight booking",
        "track boarding gate and departure time for flight",
        "book morning flight with window seat preference",
        "check baggage allowance for student ticket",
        "alert me if flight fare drops this weekend",
    ],
    7: [
        "check irctc train seat availability in 3ac",
        "track live running status of express train",
        "verify pnr confirmation for weekend rail trip",
        "check platform number for night sleeper train",
        "find overnight second ac train tickets home",
        "check irctc ewallet balance before booking",
        "show departure schedule for central railway station",
        "alert me thirty minutes before train arrives",
    ],
    8: [
        "book a quick bike ride to campus gate",
        "check traffic from kattankulathur to airport",
        "estimate fare for short commute to station",
        "find fastest route to omr before evening rush",
        "call a ride to nearby railway station now",
        "check bus timing for morning campus commute",
        "compare auto and bike ride wait times",
        "navigate to main road avoiding highway jam",
    ],
    9: [
        "lock in deep work mode mute all pings",
        "ghost notifications for ninety minutes straight",
        "start zero distraction coding sprint right now",
        "silence social apps until pomodoro timer ends",
        "enable study bunker mode on laptop and phone",
        "block distracting sites while i write paper",
        "switch workspace to pure focus playlist",
        "pause incoming alerts for evening grind session",
    ],
    10: [
        "log forty rupees upi payment for evening coffee",
        "record dinner split expense in monthly budget",
        "track bus ticket spend from today commute",
        "add stationery purchase to weekly expense sheet",
        "check total food spending so far this month",
        "note down subscription renewal charge today",
        "log cab fare paid via qr code scan",
        "summarize daily upi outflow for this week",
    ],
    11: [
        "dim screen warm lights time to wind down",
        "set morning alarm for seven am sharp",
        "start sleep checklist and close open tabs",
        "enable night shield mode before reading book",
        "remind me to plug in laptop before bed",
        "queue calm ambient rain sounds for sleep",
        "log bedtime and silence phone until morning",
        "wrap up daily tasks and prep tomorrow list",
    ],
}

PHASES = {
    "phase1_dev": [0, 1, 2],
    "phase2_academics": [3, 4, 5],
    "phase3_travel": [6, 7, 8],
    "phase4_habits": [9, 10, 11],
}

NOISE_PREFIXES = ["", "please ", "hey assistant ", "can you ", "quick ", "need to "]
NOISE_SUFFIXES = ["", " now", " today", " for me", " asap", " please"]


def generate_phase_data(phase_name: str, seed: int = 42):
    """Returns (train_texts, train_labels, test_texts, test_labels) for a phase."""
    rng = random.Random(seed + abs(hash(phase_name)) % 1000)
    train_texts, train_labels = [], []
    test_texts, test_labels = [], []

    for label in PHASES[phase_name]:
        base_sentences = TEMPLATES[label]
        # First 6 templates -> train (with light augmentation), last 2 -> held-out test
        for sent in base_sentences[:6]:
            for _ in range(3):
                p = rng.choice(NOISE_PREFIXES)
                s = rng.choice(NOISE_SUFFIXES)
                train_texts.append(f"{p}{sent}{s}".strip())
                train_labels.append(label)
        for sent in base_sentences[6:]:
            for _ in range(3):
                p = rng.choice(NOISE_PREFIXES)
                s = rng.choice(NOISE_SUFFIXES)
                test_texts.append(f"{p}{sent}{s}".strip())
                test_labels.append(label)

    return train_texts, train_labels, test_texts, test_labels
