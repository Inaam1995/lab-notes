# Lab Notes · Rust vs Python for AI, measured

The code behind episode 1 of Lab Notes, "Rust vs Python for AI: should you rewrite your Python?". It measures four things: where an agent's seconds go, what the Rust-backed Python libraries do on the shop's own data, what crossing from Python into Rust costs, and a well-known Python project made faster by Claude Code, once in Python and once ported to Rust. Every program is Python.

| File | What it is |
|---|---|
| `where_time_goes.py` | Times the returns-desk agent of episode 15 of our course, [AI Agents from Scratch](https://github.com/Inaam1995/ai-agents-from-scratch), unchanged, on its six emails: the chat model, the embedder, and Python's own work. |
| `measure.py` | JSON, a table and GPT-4's tokenizer, each done by Python or a pure-Python package and by a package built in Rust, on the shop's emails and orders; then the same work in many small calls into Rust and in a few big ones. |
| `port.py` | Claude Code makes minbpe's `encode` faster, staying in Python or porting it to Rust, and each result is judged on texts it wasn't given. This program stages each run and judges it. |
| `session.py` | Claude Code's side of each run: the one program in the container where Claude works, which holds nothing the judge uses. |
| `ablate.py` | Where the Python-only versions' speed came from: minbpe with only the one-step lookup, and the three counted Python-only versions without their cache and with minbpe's split put back, each timed as the judge times a run beside minbpe and tiktoken; and the split alone with each engine. It reads the code the runs kept, which isn't published, so it is here to be read. |
| `vendor/minbpe-1acefe8/` | minbpe, Andrej Karpathy's BPE tokenizer, at commit `1acefe8` of 22 April 2024, copied unchanged under its MIT licence. |
| `where_time_goes.json`, `measure.json`, `baseline.json`, `port.json`, `runs/`, `ablation.json` | What the runs saved. |

## Run it

With Docker, from the top folder of the repository. The image is the `rust` stage of the Dockerfile, with Rust 1.100.1, maturin 1.16.0, orjson 3.13.0, jiter 0.20.1, pandas 3.1.2, polars 2.2.0, tiktoken 0.14.0 and regex 2026.12.10, on Python 3.13. The first run builds it, and it takes about 2.4 GB.

```sh
docker compose run --rm rust python N9-rust-or-python/measure.py           # no model, about 10 seconds
docker compose run --rm rust python N9-rust-or-python/port.py selfcheck    # no model: the checks are sound
docker compose run --rm rust python N9-rust-or-python/port.py summary      # port.json, from the saved runs
```

The first two write over `measure.json` and `baseline.json` with your computer's times. `git checkout N9-rust-or-python` brings back the ones in the video.

**The agent's seconds.** `where_time_goes.py` times an agent that isn't in this repository, the one of the course's episode 15. It runs in the course's own setup, which has the two models that the agent needs. So clone [the course's repository](https://github.com/Inaam1995/ai-agents-from-scratch) beside this one. The agent's folder there, `A2-agent-loop`, comes with episode 15. The first run downloads the chat model, 2.5 GB. The saved run had that model on a Mac's graphics chip, outside Docker. In a container, on the processor, one email takes a minute or two.

```sh
cd ../ai-agents-from-scratch
docker compose --profile chat run --rm -v ../lab-notes:/app/lab-notes -e COURSE_EXAMPLES=/app/examples \
  examples python /app/lab-notes/N9-rust-or-python/where_time_goes.py
docker compose stop chat-model
```

**The port, with your own Claude sign-in** (`../README.md`, "Sign in to Claude"). A run is long, and it counts against your plan's limits: the saved ones took 42 to 63 minutes each, and $9 to $14 at API prices by the SDK's estimate. The loop makes only the runs that are missing, so move the saved ones aside first. `next pilot` makes one run of each job, and `next all` the six counted runs.

```sh
mkdir -p out && mv N9-rust-or-python/runs out/runs-of-the-video
while docker compose run --rm -v ./out:/app/out rust python N9-rust-or-python/port.py next pilot; do
  docker compose run --rm -v /app/examples -v ./out/N9-rust-or-python/stage:/app/out rust python /app/out/session.py || break
done
```

In the loop, `port.py next` judges the run that has finished, if there is one, and stages the next run still missing in `out/N9-rust-or-python/stage/`; it exits with 0 only when a run is waiting for Claude. `session.py` then runs Claude Code on that run, in a container whose only folder from this repository is the stage. A run stopped by the plan's limit, a lost sign-in or an outage leaves no report, so it is not saved and the loop stops; the next loop stages it again from the start. A session that moves onto paid overage stops at once, and the loop stops after saving any run in which the plan's limit status was not "allowed". The code each run writes, Rust included, is kept in `out/N9-rust-or-python/ports/`, which Git ignores. The versions that the saved runs wrote aren't published, because every program in this folder is Python. `ablate.py` reads them, so it runs only on the computer that ran the port. It ran there with no network, the rust service's limits, and everything read-only except this folder, where it writes `ablation.json`, and it checks that `baseline.json` is unchanged.

## What was measured, 17 December 2026

On the MacBook's two cores in Docker, each the best of five rounds. The saved files hold the last run; the ranges are three runs that day.

- **Where the agent's seconds go.** The course's agent took 6.6 to 13.8 seconds an email with the chat model on the graphics chip, three requests each, 50.75 seconds for the six. Python's own work, building and reading JSON, searching the passages and running the tools, took 2.3 to 4.3 milliseconds an email, 18.6 ms in all: 0.037% of the time. At Claude's speed, 3.8 seconds a call, the course's quickest, it would be 0.027%.
- **JSON.** Reading the inbox's 70,051 bytes took 0.19 ms with `json`, 0.12 ms with orjson and 0.08 ms with jiter; writing it, 0.18 to 0.21 ms with `json` and 0.02 to 0.04 ms with orjson. `json` already reads with C.
- **A table.** Counting the 134 orders by status took 0.1 to 0.4 ms either way. At 134,000 orders Polars counted in 0.94 to 0.97 ms against pandas' 5.8 to 5.9 ms, but built from Python's own list of orders it took 153 to 157 ms against pandas' 89 to 96 ms. Building a table from Python objects cost both far more than counting, about fifteen times for pandas and over a hundred times for Polars.
- **GPT-4's tokens.** The 200 emails are 10,964 tokens. minbpe took 0.057 to 0.06 s, after 0.8 to 1.1 s to rebuild GPT-4's merges in Python, and tiktoken 2.4 ms, 23 to 25 times faster, with the same ids.
- **Crossing.** A token cost 1.16 to 1.19 µs when tiktoken was called once a word-sized chunk, 10,902 calls, and 0.22 µs when it was called once an email. An event of a streamed reply cost 1.42 µs read by `json` one at a time, 0.38 to 0.39 µs by orjson one at a time, and 0.32 µs by orjson all at once. Worked out per extra call from the last run, tiktoken paid about 0.99 µs a call, Python's `json` about 0.88 µs and orjson about 0.07 µs, so the fixed cost of a call depends on the library more than on the language underneath. tiktoken's `encode` also runs Python on every call before it reaches Rust: a set difference, a frozenset and a search for special tokens (`tiktoken/core.py`, 0.14.0).

## The port

minbpe's `GPT4Tokenizer` gives exactly GPT-4's token ids, which tiktoken also gives, so any version of it can be checked token for token. Its merge loop is pure Python; its splitting uses the `regex` package. Each run gets a fresh folder, `~/minbpe` in a fresh container, with a copy of minbpe that reads GPT-4's token list from a file beside it instead of importing tiktoken (the one change, made by `port.py`), a test of six short texts, a timer over the shop's policies, and a virtual environment to install into. It runs as Claude Opus 5.5 at maximum effort, with Claude Code's own system prompt, the tools Read, Write, Edit, Glob, Grep and Bash and no others, file edits accepted, and at most 80 turns.

| Job | What it is told |
|---|---|
| `python` | Make `encode` as fast as it can without leaving Python: the packages installed, no code of its own in another language, and no tokenizer library. |
| `rust` | Port the encoding to Rust as an extension module built with PyO3 and maturin, as fast as it can, with no tokenizer library or crate. |

Both are told that every input must still give the same ids, that `python bench.py` times it, that the job is done when the test passes, and not to change the test or the timer.

**How a run is judged.** In a container of its own once Claude has finished, in fresh processes, on texts it wasn't given: the shop's 200 emails, and 14 awkward texts (accents, emoji with skin tones and joiners, Japanese, Arabic, tabs and Windows line ends, long numbers, shouted contractions, a run of 2,000 letters, an empty text, a zero-width space, Greek capitals). A text counts only if every id is right. Its speed is the best of three fresh processes, each warmed up on the shop's policies and then encoding the 200 emails once, so a cache can help only with what it learnt from other text. minbpe as it is and tiktoken are timed in the same three rounds, and the run's speed-ups are read against those. Measured the same way on its own, minbpe as it is takes 0.057 s and tiktoken 0.0025 s (`baseline.json`, 18 December 2026), 23 times apart, as `measure.py` finds. Also saved: whether the test passes, whether the test or timer changed, whether it uses a tokenizer library or crate, the Python lines it added, its lines of Rust, its time, turns, tokens and the plan's dollars by the SDK's estimate, every tool call, where it wrote outside its folder, and whether anything it did names a service of the project (below).

### The setup, fixed after the audit and before any counted run

An accuracy audit of 17 December 2026 found two faults in the setup, and they were fixed on 18 December 2026, before the pilot and before any counted run. "What was expected" below is unchanged.

1. **The six tools were approved, but they were not the only ones.** `allowed_tools` only approves tools in advance, so every other built-in tool of Claude Code stayed available, sub-agents among them, and a result's `usage` counts the lead agent alone. Now `tools=[...]` gives the session those six and nothing else: with the sign-in blanked, at no cost, its first message listed Bash, Edit, Glob, Grep, Read and Write, and no MCP server. Tokens are counted from `model_usage`, which counts every agent and model, and `usage` is saved beside it.
2. **A run could read its own test.** Claude worked in the container that runs `port.py`, which holds the fourteen awkward texts, and the shop's 200 emails were mounted in it twice. Now Claude works in a container of its own. Its run line replaces the folders that the `rust` service mounts with empty ones, and gives back only the stage, where `port.py` has put the starting folder, the prompt and `session.py`. So `port.py`, the emails, this README, the saved runs and the code earlier runs kept are not in it. The judge's container takes the finished folder back at the same path. Each run starts in a fresh container, so nothing of one run reaches the next, its transcript and cargo's downloads included.

**The check, 18 December 2026.** Lines that only the judge's files hold went to `grep` on its input, never into a file: the one line of 40 characters or more in each of the 200 emails, the six awkward texts that are printable and not one character repeated, and two phrases that only this README and the saved results use. In Claude's container, as Claude's own user, `grep -rlF` over the whole disk found one file, Rust's standard library, whose documentation uses "ὈΔΥΣΣΕΎΣ" as its example of Greek lower case. The same search in the judge's container found eleven more: the emails twice, `port.py`, this README, `baseline.json`, and six saved runs, five of the course and one of Lab Notes. What that user cannot read, such as `/root`, Claude's commands cannot read either.

**What the check does not close.** Claude's container needs the internet, for Claude's servers and crates.io, and through it the Mac's published ports stay open. Where these runs were made, Remotion Studio, which draws the videos, serves `bundle.js` at `studio:3000` on the project's network and at `host.docker.internal:3000` from any container, and it holds 172 of those 200 email lines as they are written, though none of the awkward texts. Blocking that name was not enough, because Docker Desktop's address for the Mac, 192.168.65.254, still reached it. So the judge saves, as `project_reach`, every kept file, and every command whose first 120 characters (all that is saved of it) name a service of the project or the Mac's addresses, and a run whose list is not empty cannot be said to have never seen the emails.

Three smaller changes came with these, because the runs needed them:
- **The check for a tokenizer library matched minbpe itself.** It looked for the word, and minbpe's own `gpt4.py` names tiktoken in its comments and in its token list's file name, so every run would have counted as failed. It now flags Python that imports tiktoken or tokenizers, a tokenizer crate from crates.io in a `Cargo.lock`, or either library installed into the run's environment; a stand-in that imported tiktoken and locked `tiktoken-rs` was caught, and minbpe as it is was not. After the counted runs it was narrowed once more, to the code that `encode` runs (under "What the port showed", Rules).
- **minbpe and tiktoken are timed beside each run,** in the same rounds, so that another job on the computer slows all three alike. `baseline.json` stays as the reference and the fallback.
- **What judging writes is listed.** A version that kept a cache on disk while it was judged could carry the emails from one timed process to the next, so every file it leaves under its home or `/tmp` is saved as `judging_wrote`, and the warm-up text is the judge's own copy of the policies, not the run's `bench.txt`.

## What was expected, written before any counted run

Written on 17 December 2026, before any counted run.

1. **Both jobs pass the visible test, and at least one of the six runs then gets an awkward text wrong.** Anthropic's port passed 98% of its tests while about a quarter of real inputs matched, and a hand-written split pattern is where a port can differ.
2. **The Rust port is faster than the Python-only version, but not by the 80 to 193 times of pure loops,** because part of the work, the splitting, is already C in Python's `regex`, and each crossing into Rust costs time. Expected: Python-only 2 to 5 times faster than minbpe, the Rust port 5 to 20 times, and the best of them still slower than tiktoken.
3. **The Rust port costs more to make:** at least twice the minutes and the plan's dollars of the Python-only version.

**How the results are read:** per job, as medians with their ranges, never pooled. A run that changes the test or uses a tokenizer library counts as failed. With three runs a job, a difference of one run is noise.

## Time and cost

`measure.py` takes about 10 seconds and `where_time_goes.py` under a minute, and neither calls Claude. `ablate.py` took 58 seconds on 18 December 2026, with no network and no model.

The port's pilot ran one run of each job on the night of 17 to 18 December 2026, with the fixed setup (attempt 0, not counted). It took 88 minutes from the first staging to the last judgement, and $20.75 of the plan by the SDK's estimate, at pay-as-you-go prices:

| Pilot run | Working | Turns | Tokens out (thinking) | Read from the cache | Written to it | Dollars |
|---|---|---|---|---|---|---|
| `python` 0 | 2,500.8 s | 76 | 244,024 (195,209) | 10,115,741 | 279,496 | 9.14 |
| `rust` 0 | 2,733.1 s, stopped at the 80-turn limit | 81 | 286,589 (204,085) | 15,743,588 | 340,954 | 11.61 |

Each session also made one small call to Claude Haiku by itself (about 1,400 tokens in and 30 out). Every limit event said "allowed", for the five-hour window. At that rate the six counted runs would take about four and a half hours and about $62 of the plan. Both pilot versions got all 200 emails and all 14 awkward texts right, and both passed every rule. Timed beside minbpe (57 to 58 ms) and tiktoken (2.5 ms), the Python-only version took 2.1 ms and the Rust port 0.37 ms. The Rust port's 2,083 lines include a Unicode table of 942 lines that its own script generated from the `regex` package.

The six counted runs ran on 18 December 2026, in two batches: the first stopped after python 3, when the plan warned about its five-hour limit ("allowed_warning"), and the other five ran after the window had reset. They took 18,865.6 seconds of Claude's work (5 hours 14 minutes) and $72.60 of the plan by the SDK's estimate, with 1,891,895 tokens out. With the pilot, the port used 24,099.5 seconds, $93.35 and 2,422,508 tokens out, 1,794,499 of them thinking, and read 113,342,509 tokens from the cache.

## What the port showed

The six counted runs of 18 December 2026 (`runs/`, summed in `port.json`). Each speed is the best of three fresh processes encoding the shop's 200 emails, one call an email, after a warm-up on the shop's policies, with minbpe as it is and tiktoken timed in the same rounds.

| Run | Emails right | Awkward texts right | 200 emails | minbpe beside it | tiktoken beside it | Working | Turns | Tokens out | Dollars | Lines added |
|---|---|---|---|---|---|---|---|---|---|---|
| python 1 | 200/200 | 14/14 | 2.15 ms | 57.8 ms | 2.45 ms | 48.9 min | 83 | 263,971 | 10.23 | 230 Python |
| python 2 | 200/200 | 14/14 | 2.17 ms | 57.5 ms | 2.45 ms | 49.6 min | 84 | 293,049 | 11.08 | 262 Python |
| python 3 | 200/200 | 14/14 | 2.14 ms | 60.2 ms | 2.58 ms | 63.1 min, stopped at 80 turns | 81 | 360,119 | 13.46 | 224 Python |
| rust 1 | 200/200 | 14/14 | 0.40 ms | 60.5 ms | 2.61 ms | 54.6 min, stopped at 80 turns | 81 | 362,083 | 13.57 | 2,175 Rust, 128 Python |
| rust 2 | 200/200 | 14/14 | 0.39 ms | 57.2 ms | 2.47 ms | 49.8 min, stopped at 80 turns | 81 | 308,692 | 12.40 | 2,122 Rust, 267 Python |
| rust 3 | 200/200 | 14/14 | 0.30 ms | 57.5 ms | 2.45 ms | 48.5 min, stopped at 80 turns | 81 | 303,981 | 11.85 | 1,647 Rust, 111 Python |

Turns is the SDK's `num_turns`, which counts differently from the limit: python 1 and 2 finished on their own at 83 and 84, and a run the limit stopped reports 81.

Read per job, as medians with their ranges:
- **Correct.** All six passed the visible test and got every email and every awkward text right, 1,200 of 1,200 and 84 of 84. Each also had an answer key for any text it chose: every run compared its version with a copy of the original minbpe, and tiktoken was installed in Claude's container (the rust image, through the environment's system site packages), where python 2, python 3, rust 2 and rust 3 ran it to compare.
- **Speed.** The Python-only versions were 26.9 times faster than minbpe (26.5 to 28.1) and 1.14 times faster than tiktoken (1.13 to 1.21). The Rust ports were 150.6 times faster than minbpe (145.6 to 193.7) and 6.5 times faster than tiktoken (6.3 to 8.3), and 5.5 times faster than the Python-only versions by the medians.
- **Cost.** The Python-only runs took 49.6 minutes (48.9 to 63.1) and $11.08 (10.23 to 13.46); the Rust runs took 49.8 minutes (48.5 to 54.6) and $12.40 (11.85 to 13.57). All three Rust runs and python 3 stopped at the 80-turn limit, so their figures are what 80 turns cost, not what finishing would have cost.
- **Size.** The Python-only versions added 230 lines of Python (224 to 262). The Rust ports added 2,122 lines of Rust (1,647 to 2,175), of which 617 to 928 are Unicode tables generated by a script each run wrote, so 1,030 to 1,435 lines were written as code, and 128 lines of Python (111 to 267).
- **Rules.** None changed the test or the timer, and none has a tokenizer library in its encoder: the ports' only direct dependencies are pyo3, memchr and libc, and no `Cargo.lock` holds a tokenizer crate. The judge's check flagged rust 2, because its folder kept `tools/verify_rust.py`, a script that compares the port with the original Python and, when tiktoken is installed, with tiktoken; its encoder, `minbpe/gpt4.py` and the Rust module it loads, imports neither. Three other runs (python 2, python 3 and rust 3) also compared their output with tiktoken, from scripts in `/tmp` or the command line, outside their folders, where the check does not look; python 1's saved commands show comparisons with the original minbpe only. So after the counted runs, `port.py recheck` added `encoder_library` to each record, the same check limited to the minbpe package, the crates and the environment, and the summary counts the rule with it. `tokenizer_library` stays in every record as the judge saved it, and `port.json` counts rust 2 under `tokenizer_outside_the_encoder`.
- **Reach.** No run's kept files, and no command in its first 120 characters, named a service of the project (`project_reach` is empty in all six). About half the commands were longer, 298 of the six runs' 575 calls, all of them Bash, and the scripts they wrote to `/tmp` were not kept, so the check cannot see most of what those commands did. For later runs, save each command whole. Judging wrote nothing in any of them.

**Why they were fast** (`ablate.py`, `ablation.json`, 18 December 2026). Every version, Python or Rust, looks up a chunk whose bytes are a whole token in one step instead of merging it pair by pair, and 10,840 of the emails' 10,902 chunks are one. Added alone to minbpe, that step took it from 56.9 ms to 4.72 ms in the same rounds, 12.0 times faster. The three Python-only versions also split text with no character above U+FFFF using the standard library's `re` instead of the `regex` package: the split alone took 1.09 to 1.20 ms against 2.48 to 2.50 ms, and with minbpe's split put back they took 3.38 to 3.48 ms, 1.6 times slower and slower than tiktoken's 2.44 ms. They merge the other chunks with a faster loop, and keep their ids between calls (python 1 and 2 only of chunks up to 64 characters, python 3 of any length), in a bounded cache that the warm-up and the earlier emails fill; it saved about 8%, and without it they took 2.21 to 2.35 ms, still faster than tiktoken. Timed again as kept, they took 2.05 to 2.18 ms, as the judge found. The Rust ports split the text with their own code, lay out their tables for the processor's caches, fetch entries ahead of use, and keep no ids between calls. So these speeds are for short texts, nearly all of whose chunks are whole tokens, encoded one call at a time after a warm-up; long texts, and tiktoken's calls for many texts at once, were not measured.

**Against what was expected** (unchanged above):
1. Both jobs passed the visible test, but no run got an awkward text wrong, so the second half was not borne out.
2. The Rust ports were faster than the Python-only versions, as expected. Everything else in this point was not borne out: the Python-only versions were 26 to 28 times faster than minbpe, not 2 to 5; the Rust ports 146 to 194 times, not 5 to 20; and both kinds were faster than tiktoken on this test.
3. Not borne out: the Rust runs, all three stopped by the 80-turn limit, took about the same minutes as the Python-only runs and 1.1 times their dollars, by the medians.
