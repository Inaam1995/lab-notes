"""Where the Python-only versions' speed came from: an ablation, with no model and no network.

Every version Claude Code made looks up a chunk that is a whole token in one step. This program times minbpe with
only that lookup added, the three counted Python-only versions as they were kept, the same without their cache, and
the same with minbpe's own `regex` split put back, beside minbpe as it is and tiktoken. Each is timed the way
port.py's judge times a run: a fresh process, warmed up on the shop's policies, then the 200 emails one call each,
the best of five rounds. It also times the split alone with each engine, and counts the emails' chunks that are
whole tokens. It writes ablation.json beside itself and nothing else (temporary folders aside), and checks at the
end that baseline.json, which port.json and the README quote, is unchanged.

It reads the code the counted runs kept, which isn't published, so it runs only on the computer that ran the port,
and it is here to be read. There it ran in the rust image, with no network, the rust service's limits, and
everything but this folder read-only.
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import regex
import tiktoken

import port  # the judge: its setup, its probe, the emails and the warm-up; importing it writes nothing

ROUNDS = 5
COUNTED = ("python.1", "python.2", "python.3")
here = Path(__file__).parent
root = Path(tempfile.mkdtemp(prefix="ablate-"))
baseline = (here / "baseline.json").read_bytes()


def patch(path, old, new):
    text = path.read_text()
    assert text.count(old) == 1, (path, old)
    path.write_text(text.replace(old, new))


def fresh(name):
    """minbpe as the judge sets it up for a run, with its own environment."""
    port.setup(root / name)
    return root / name


def kept(name, run):
    """A counted run's version, as it was kept."""
    work = fresh(name)
    for p in (port.kept / run / "minbpe").glob("*.py"):
        shutil.copy(p, work / "minbpe" / p.name)
    return work


# minbpe with only the one-step lookup: a chunk that is a whole token takes its id from a dict, and every other chunk
# goes through minbpe's own merge loop. Its own `regex` split, and no cache.
LOOKUP = '''
    def encode_ordinary(self, text):
        ids = []
        for chunk in re.findall(self.compiled_pattern, text):
            tid = self._whole.get(chunk)
            if tid is not None:
                ids.append(tid)
            else:
                ids.extend(self._encode_chunk(chunk.encode("utf-8")))
        return ids

    def _encode_chunk(self, text_bytes):
        # before we start processing bytes'''
WHOLE = '''        self.register_special_tokens(GPT4_SPECIAL_TOKENS)
        self._whole = {}
        for token, rank in mergeable_ranks.items():
            try:
                self._whole[token.decode("utf-8")] = rank
            except UnicodeDecodeError:
                pass
'''
# The lines that turn off each version's cache, and that put minbpe's `regex` split back in place of its
# standard-library `re` split.
NO_CACHE = {
    "python.1": ("        if len(chunk) <= 64:\n", "        if False:\n"),
    "python.2": ("        if len(chunk) <= _CACHED_CHUNK_LEN:\n", "        if False:\n"),
    "python.3": ("            ids = self._chunk_cache[chunk] = tuple(ids)\n", "            ids = tuple(ids)\n"),
}
REGEX_SPLIT = {
    "python.1": ("        self._bmp_pattern = _bmp_split_pattern(self.pattern)\n", "        self._bmp_pattern = None\n"),
    "python.2": ("        if _bmp_split_applies(text):\n", "        if False:\n"),
    "python.3": ("            text_chunks = self._split(text)\n", "            text_chunks = self.compiled_pattern.findall(text)\n"),
}
# Each version's own standard-library split, as its tokenizer gets it.
FAST_SPLIT = {
    "python.1": "g._bmp_split_pattern(g.GPT4_SPLIT_PATTERN).findall",
    "python.2": "g._bmp_split_findall()",
    "python.3": "g._get_fast_split()",
}
# The split alone, over the 200 emails, in one process: minbpe's `regex` pattern against the version's own `re` one,
# which must give the same chunks. The best of seven.
SPLIT = """import json, sys, time
sys.path.insert(0, '.')
import regex
from minbpe import gpt4 as g
texts = json.load(open(sys.argv[1]))
slow, fast = regex.compile(g.GPT4_SPLIT_PATTERN).findall, {fast}
assert all(fast(t) == slow(t) for t in texts)
def best(split):
    times = []
    for _ in range(7):
        started = time.perf_counter()
        for t in texts:
            split(t)
        times.append(time.perf_counter() - started)
    return min(times)
print(json.dumps({{'regex': best(slow), 're': best(fast)}}))
"""

versions = {"minbpe": fresh("minbpe"), "minbpe, lookup only": fresh("lookup")}
gpt4_py = versions["minbpe, lookup only"] / "minbpe" / "gpt4.py"
patch(gpt4_py, "from .regex import RegexTokenizer\n", "import regex as re\nfrom .regex import RegexTokenizer\n")
patch(gpt4_py, "        self.register_special_tokens(GPT4_SPECIAL_TOKENS)\n", WHOLE)
patch(gpt4_py, "\n    def _encode_chunk(self, text_bytes):\n        # before we start processing bytes", LOOKUP)
for run in COUNTED:
    name = run.replace(".", " ")
    versions[name] = kept(run, run)
    versions[f"{name}, no cache"] = kept(f"{run}-no-cache", run)
    patch(versions[f"{name}, no cache"] / "minbpe" / "gpt4.py", *NO_CACHE[run])
    versions[f"{name}, regex split"] = kept(f"{run}-regex-split", run)
    patch(versions[f"{name}, regex split"] / "minbpe" / "gpt4.py", *REGEX_SPLIT[run])

warm = root / "policies.txt"  # the judge's warm-up text
warm.write_text(port.BENCH)
expected = [port.gpt4.encode(text) for text in port.emails]
seconds = {name: [] for name in [*versions, "tiktoken"]}
right = {}
for n in range(ROUNDS):  # side by side in every round, so that a busy computer slows them all alike
    for name, work in versions.items():
        got = port.probe(work, port.emails, warm=str(warm))
        seconds[name].append(got["seconds"])
        right[name] = min(right.get(name, len(expected)), sum(a == b for a, b in zip(got["ids"], expected)))
    seconds["tiktoken"].append(port.probe(versions["minbpe"], port.emails, "tiktoken", sys.executable, str(warm))["seconds"])
    print(f"round {n + 1} of {ROUNDS}", file=sys.stderr, flush=True)

texts = root / "emails.json"
texts.write_text(json.dumps(port.emails))
split = {}
for run in COUNTED:
    work = versions[run.replace(".", " ")]
    (work / "_split.py").write_text(SPLIT.format(fast=FAST_SPLIT[run]))
    out = subprocess.run([str(work / ".venv" / "bin" / "python"), "_split.py", str(texts)], cwd=work, capture_output=True, text=True, check=True)
    split[run.replace(".", " ")] = json.loads(out.stdout)

sys.path.insert(0, str(versions["minbpe"]))
from minbpe.gpt4 import GPT4_SPLIT_PATTERN  # noqa: E402  (minbpe's own split)

chunks = [chunk for text in port.emails for chunk in regex.findall(GPT4_SPLIT_PATTERN, text)]
whole = set()
for token in port.gpt4._mergeable_ranks:
    try:
        whole.add(token.decode("utf-8"))
    except UnicodeDecodeError:
        pass

result = {
    "rounds": ROUNDS,
    "versions": {"python": sys.version.split()[0], "regex": regex.__version__, "tiktoken": tiktoken.__version__},
    "chunks": len(chunks),
    "whole_token_chunks": sum(chunk in whole for chunk in chunks),
    "seconds": {name: min(s for s in values if s is not None) for name, values in seconds.items()},
    "right": right,
    "split_seconds": split,
}
(here / "ablation.json").write_text(json.dumps(result, indent=1) + "\n")
print(json.dumps(result, indent=1))

best = result["seconds"]
assert all(n == len(port.emails) for n in right.values()), right
assert best["minbpe, lookup only"] < best["minbpe"] / 10
assert all(best[f"python {i}, regex split"] > best[f"python {i}"] for i in (1, 2, 3))
assert (here / "baseline.json").read_bytes() == baseline, "baseline.json changed"
