"""Where an agent's seconds go: the returns-desk agent of our course's episode 15, timed on its six emails.

The agent is the course's own (A2-agent-loop/agent.py in its repository), unchanged. Every request it sends
goes through urllib, so one wrapper around urlopen times its two waits: the chat model and the
embedder. What is left of each email's time is Python's own work: building and reading JSON,
searching the passages, and running the tools. That share is the most a rewrite could save.

Run, from a copy of the course's repository beside this one, which has the agent and its two models (README.md):
    docker compose --profile chat run --rm -v ../lab-notes:/app/lab-notes -e COURSE_EXAMPLES=/app/examples \
      examples python /app/lab-notes/N9-rust-or-python/where_time_goes.py
"""
import io
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

here = Path(__file__).parent
course = Path(os.environ["COURSE_EXAMPLES"])
sys.path.insert(0, str(course / "A2-agent-loop"))

waits = {"model": 0.0, "embedder": 0.0}
plain = urllib.request.urlopen


def urlopen(request, *args, **kwargs):
    """urllib's urlopen, counting the time until the whole answer is in as waiting."""
    started = time.perf_counter()
    body = plain(request, *args, **kwargs).read()
    waits["embedder" if request.full_url.endswith("/embeddings") else "model"] += time.perf_counter() - started
    return io.BytesIO(body)


urllib.request.urlopen = urlopen
import agent  # noqa: E402  after the wrapper: it loads the search, which embeds every passage once

shop = course / "shop"
emails = {email["id"]: email for email in json.loads((shop / "emails.json").read_text())}
rows = []
for case in json.loads((shop / "desk_cases.json").read_text()):
    email = emails[case["email"]]
    text = f"From: {email['from']}\nDate: {email['date']}\nSubject: {email['subject']}\n\n{email['body']}"  # as returns_desk.py hands it over
    waits.update(model=0.0, embedder=0.0)
    started = time.perf_counter()
    messages = agent.agent(text)
    seconds = time.perf_counter() - started
    requests = sum(message["role"] == "assistant" for message in messages)
    rows.append({"email": case["name"], "seconds": seconds, **waits, "python": seconds - waits["model"] - waits["embedder"], "requests": requests})
    print(f"{case['name']:<10} {seconds:6.2f} s: model {waits['model']:6.2f} s, embedder {waits['embedder'] * 1000:5.0f} ms, Python {rows[-1]['python'] * 1000:5.1f} ms, {requests} requests", flush=True)

total = {key: sum(row[key] for row in rows) for key in ("seconds", "model", "embedder", "python", "requests")}
share = total["python"] / total["seconds"]
# At Claude's speed: the course's quickest Claude call, a label in episode 45, took 3.8 s at the median (N3-local-vs-claude/scoreboard.json, which comes with a later video).
claude = 3.8
at_claude = total["python"] / (total["python"] + total["embedder"] + total["requests"] * claude)
result = {"model": "Qwen3-4B-Instruct-2507", "emails": rows, "total": total, "python_share": share, "claude_seconds_a_call": claude, "python_share_at_claude": at_claude}
(here / "where_time_goes.json").write_text(json.dumps(result, indent=1) + "\n")
print(f"Python's own work: {share:.3%} of the time with the laptop's model, {at_claude:.3%} at Claude's speed.")

# The parts add up to the whole, and Python's own work is a small part of it, as the video says.
assert abs(total["model"] + total["embedder"] + total["python"] - total["seconds"]) < 1e-6
assert 0 < share < 0.05, share
