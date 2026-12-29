"""Claude Code's side of the port: the one program in the container where Claude works (port.py stages and judges each run).

That container holds nothing the judge uses. Its run line replaces every folder of the repository that the rust
service mounts with an empty one, and gives back only the stage, where port.py put the starting folder, the
prompt and a copy of this program. Claude works on a copy of the starting folder at ~/minbpe, the path the judge
uses in its own container too, so the virtual environment works in both. When the session ends, the folder and
what the session reported go back to the stage. A session stopped by the plan's limit, a lost sign-in or an
outage leaves no report, so port.py never saves it, and stages the run again from the start.

    docker compose run --rm -v /app/examples -v ./out/N9-rust-or-python/stage:/app/out rust python /app/out/session.py
"""
import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from claude_agent_sdk import AssistantMessage, ClaudeAgentOptions, RateLimitEvent, ResultMessage, SystemMessage, ToolUseBlock, query

stage = Path(__file__).parent  # /app/out in this container: the stage, the one folder of the repository in it
work = Path.home() / "minbpe"
TOOLS = ["Read", "Write", "Edit", "Glob", "Grep", "Bash"]


def files():
    return {p for root in (Path.home(), Path("/tmp")) for p in root.rglob("*") if p.is_file()}


async def main():
    (stage / "session.json").unlink(missing_ok=True)
    shutil.copytree(stage / "start", work, symlinks=True)
    venv = work / ".venv"
    subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", str(venv)], check=True)
    before = files()
    options = ClaudeAgentOptions(
        model="claude-opus-5-5", effort="max", cwd=str(work),
        system_prompt={"type": "preset", "preset": "claude_code"},
        setting_sources=["project"],  # this folder's settings only: nothing from anyone's own setup
        tools=TOOLS,  # the only built-in tools it has: no sub-agents and no web pages
        allowed_tools=TOOLS, permission_mode="acceptEdits",  # all six approved in advance, and file edits accepted
        max_turns=80, env={"VIRTUAL_ENV": str(venv), "PATH": f"{venv}/bin:{os.environ['PATH']}"},
    )
    began, calls, results, error, limits, tools = time.time(), [], [], None, set(), None
    try:
        async for m in query(prompt=(stage / "prompt.txt").read_text(), options=options):
            if isinstance(m, SystemMessage) and m.subtype == "init":
                tools = m.data.get("tools")
                print(f"tools: {tools}", flush=True)
            elif isinstance(m, AssistantMessage):
                for b in m.content:
                    if isinstance(b, ToolUseBlock):
                        target = str(b.input.get("command") or b.input.get("file_path") or " in ".join(str(b.input[k]) for k in ("pattern", "path") if b.input.get(k)))[:120]
                        calls.append({"tool": b.name, "target": target})
                        print(f"{(time.time() - began) / 60:6.1f} min  {b.name:<5} {target}", flush=True)
            elif isinstance(m, ResultMessage):
                results.append(m)
            elif isinstance(m, RateLimitEvent):
                limits.add((m.rate_limit_info.status, m.rate_limit_info.rate_limit_type))
                if m.rate_limit_info.rate_limit_type == "overage":  # paid extra usage: stop at once, so that a run never costs more than the plan
                    sys.exit("Not saved, and the batch stops: the session moved onto paid overage.")
    except Exception as failure:
        error = f"{type(failure).__name__}: {failure}"[:300]
    last = results[-1] if results else None
    if (error or not last or last.is_error) and not (last and last.subtype == "error_max_turns"):  # running out of turns is the job's own result; a limit or an outage is not
        (stage / "session.json").unlink(missing_ok=True)
        sys.exit(f"Not saved, and the batch stops: {error or (last and last.result)}")
    seconds = round(time.time() - began, 1)

    usage, model_usage = {}, {}  # usage counts the lead agent alone; model_usage counts every agent and model, so tokens come from it
    for r in results:
        for key, value in (r.usage or {}).items():
            if isinstance(value, (int, float)):
                usage[key] = usage.get(key, 0) + value
        for model, counts in (r.model_usage or {}).items():
            for key, value in counts.items():
                if isinstance(value, (int, float)):
                    model_usage.setdefault(model, {})[key] = model_usage.get(model, {}).get(key, 0) + value
    tokens = {name: sum(counts.get(key, 0) for counts in model_usage.values()) for name, key in
              (("input", "inputTokens"), ("cache_read", "cacheReadInputTokens"), ("cache_write", "cacheCreationInputTokens"), ("output", "outputTokens"))}
    # Where it wrote outside its folder, two levels deep: a version that needs one of these places fails in the judge's container.
    outside = sorted({str(root.joinpath(*p.relative_to(root).parts[:2])) for p in files() - before if work not in p.parents
                      for root in (Path.home(), Path("/tmp")) if root in p.parents})
    shutil.copytree(work, stage / "end", symlinks=True, ignore=shutil.ignore_patterns("target", "__pycache__"))
    record = {
        "when": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seconds_working": seconds,
        "turns": sum(r.num_turns for r in results), "dollars": round(sum(r.total_cost_usd or 0 for r in results), 4),
        "tokens": tokens, "usage": usage, "model_usage": model_usage, "tools": tools, "calls": calls,
        "answer": (last.result or "")[:800], "limits": sorted(limits, key=str), "error": error, "outside": outside,
    }
    (stage / "session.json").write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    print(f"Finished in {seconds} s: {record['turns']} turns, {tokens['output']} tokens out, ${record['dollars']} by the SDK's estimate.", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
