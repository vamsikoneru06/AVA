"""Built-in daily-life skills AVA ships with, plus the phrases its brain is first trained on.

Everything here is a starting point: corrections you make (/wrong) and skills you
teach (ava teach) are learned on top of it and consolidated into the weights by `ava sleep`.
"""

BASE_INTENTS = {
    "todo_add": [
        "add buy milk to my todo list", "put call the bank on my tasks", "new task finish the report",
        "todo pay the electricity bill", "add a task to clean my room", "i need to do laundry add it to my list",
        "add groceries to my to do list", "add submit assignment to todos", "put renew passport on my list",
        "new todo book dentist appointment", "add fix the bike to my tasks", "i have to email the landlord add it",
        "add a todo to water the plants", "new task: pick up the kids at 4", "add renew car insurance to my tasks",
    ],
    "todo_list": [
        "show my todo list", "what are my tasks", "list my todos", "what do i need to do",
        "show pending tasks", "what is on my to do list", "open tasks please", "display my to do list",
        "what's left to do", "anything pending on my list", "show me my tasks", "which tasks are not done yet", "what is on my plate", "show everything on my todo", "list my open todos",
    ],
    "todo_done": [
        "mark buy milk as done", "i finished the report", "done with laundry", "complete task 3",
        "check off groceries", "task 2 is done", "mark the first task complete", "i did the dishes cross it off",
        "finished paying the bill", "tick off call the bank", "remove task 4 it's finished", "i completed my assignment", "cross off the groceries", "mark task one done", "the report is finished mark it done",
    ],
    "remind_add": [
        "remind me to call mom at 6pm", "set a reminder for the meeting tomorrow at 9",
        "remind me in 20 minutes to drink water", "alert me at 5 to leave for the airport",
        "reminder take medicine at 9pm", "ping me in an hour about the laundry", "remind me on friday to pay rent",
        "don't let me forget the dentist at 3pm", "remind me tomorrow morning to stretch",
        "set an alarm reminder in 10 minutes to check the oven", "nudge me tonight to back up my laptop",
        "remind me to submit the form on monday",
    ],
    "remind_list": [
        "show my reminders", "what reminders do i have", "list upcoming reminders", "any reminders for today",
        "what am i supposed to remember", "show scheduled alerts", "upcoming reminders please",
        "what did i ask you to remind me about", "display all my reminders", "do i have any reminders set", "list my alerts", "what alerts are coming up", "upcoming reminders this week",
    ],
    "note_add": [
        "note that the wifi password is on the router", "write down the parking spot is level 3",
        "take a note meeting moved to thursday", "remember that sarah likes dark chocolate",
        "jot down idea for a budgeting app", "save a note the gate code is 4521", "make a note to research flights",
        "note: car service due in march", "write this down the plumber number is in my email",
        "keep in mind that the gym closes at 10", "add a note about the book recommendation dune", "remember that the spare key is under the mat", "note the locker number is 42", "write down that the meeting room is b12",
    ],
    "note_list": [
        "show my notes", "what notes do i have", "find my note about wifi", "search notes for parking",
        "what did i write down", "list all notes", "read my notes", "do i have a note about the gate code",
        "look up my notes on flights", "show notes containing chocolate",
    ],
    "expense_add": [
        "spent 250 on groceries", "paid 40 for uber", "log expense 120 food", "i spent 15 dollars on coffee",
        "bought shoes for 2000", "expense 500 rent", "paid 60 for electricity", "coffee cost me 4",
        "lunch was 350 rupees", "add expense 89 for internet bill", "i paid 1200 for the train tickets",
        "track 30 spent on snacks", "spent 80 on dinner", "taxi cost me 300", "bought a book for 12", "dinner cost 45", "groceries were 1500", "i paid 20 for parking", "the movie tickets cost 600", "spent 9 bucks on lunch",
    ],
    "expense_report": [
        "how much did i spend this month", "show my expenses", "spending summary", "what did i spend on food",
        "monthly expense report", "how much have i spent today", "total spending this week",
        "break down my expenses by category", "where is my money going", "list my recent expenses", "show spending by category", "how much did i spend on food this month", "what have i spent this week",
    ],
    "habit_log": [
        "i drank water", "did my workout today", "log habit meditation", "i went for a run",
        "finished reading for 20 minutes", "track that i meditated", "habit done journaling",
        "i went to the gym", "i stretched this morning", "mark today's workout as done",
        "i practiced guitar", "log that i drank 8 glasses of water", "did 30 pushups today", "i read before bed", "went swimming this morning", "i did yoga", "walked 10000 steps today", "i meditated for 10 minutes", "flossed my teeth", "slept 8 hours last night",
    ],
    "habit_status": [
        "how are my habits going", "show my habit streaks", "what's my workout streak",
        "did i meditate today", "habit progress", "list my habits", "which habits are left today",
        "how many days in a row have i exercised", "show habit tracker", "show my streaks", "how is my meditation streak", "streak status", "how consistent have i been with my habits", "my habit stats",
    ],
    "timer": [
        "set a timer for 25 minutes", "start a pomodoro", "timer 10 minutes", "count down 5 minutes",
        "start a 15 minute focus session", "set a 3 minute timer for tea", "timer for half an hour",
        "begin a 45 minute study timer", "start focus mode for 50 minutes", "give me a 2 minute countdown",
    ],
    "calc": [
        "what is 15 percent of 230", "calculate 1250 divided by 4", "what's 12 times 7", "345 + 789",
        "compute 2 to the power of 10", "how much is 18% tip on 64", "what is 999 minus 123",
        "divide 7500 by 3", "calculate (12 + 8) * 3", "square root of 144", "calculate 100 plus 45", "what is 30 plus 12 minus 4", "work out 64 times 3",
    ],
    "time_date": [
        "what time is it", "what's the date today", "what day is it", "how many days until christmas",
        "days until 2027-01-01", "what is today's date", "current time please", "which week of the year is it",
        "how many days left until friday", "tell me the time",
    ],
    "weather": [
        "what's the weather", "weather in london", "will it rain today", "how hot is it outside",
        "temperature in new york", "do i need an umbrella", "weather forecast for hyderabad",
        "is it cold outside", "how's the weather tomorrow", "check the weather in tokyo",
    ],
    "briefing": [
        "good morning", "what's my day look like", "brief me", "daily summary", "give me my daily briefing",
        "what do i have today", "plan my day", "morning update", "catch me up", "today's overview", "morning ava", "what is on today", "give me a summary of my day", "how does today look",
    ],
    "help": [
        "what can you do", "help", "show me commands", "how do i use you", "what are your skills",
        "list your features", "i need help using ava", "how does this work", "what are you capable of", "what kind of things can you do",
    ],
}

# Keyword shortcuts: when an input starts with one of these words the brain is skipped
# and the skill runs directly (fast, scriptable, and never wrong).
KEYWORDS = {
    "todo": "todo_add", "task": "todo_add",
    "todos": "todo_list", "tasks": "todo_list",
    "done": "todo_done", "finished": "todo_done",
    "remind": "remind_add", "reminder": "remind_add",
    "reminders": "remind_list",
    "note": "note_add", "notes": "note_list",
    "spent": "expense_add", "spend": "expense_add", "expense": "expense_add", "paid": "expense_add",
    "expenses": "expense_report", "spending": "expense_report",
    "habit": "habit_log", "habits": "habit_status",
    "timer": "timer", "pomodoro": "timer",
    "calc": "calc", "calculate": "calc", "compute": "calc", "=": "calc",
    "time": "time_date", "date": "time_date",
    "weather": "weather",
    "today": "briefing", "brief": "briefing",
    "help": "help",
}

DESCRIPTIONS = {
    "todo_add": "add a task", "todo_list": "show tasks", "todo_done": "complete a task",
    "remind_add": "set a reminder", "remind_list": "show reminders",
    "note_add": "save a note", "note_list": "show / search notes",
    "expense_add": "log an expense", "expense_report": "spending summary",
    "habit_log": "log a habit", "habit_status": "habit streaks",
    "timer": "countdown timer", "calc": "calculator", "time_date": "time & date",
    "weather": "weather", "briefing": "daily briefing", "help": "help",
}
