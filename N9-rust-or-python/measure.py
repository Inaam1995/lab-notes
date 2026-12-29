"""The Rust you already run, measured on the shop's own data. Each job is done twice: by Python's
standard library or a pure-Python package, and by a package whose core is written in Rust. Then what
crossing from Python into Rust costs: the same work asked for in many small calls, and in a few big ones.

Run:  docker compose run --rm rust python N9-rust-or-python/measure.py
"""
import json
import platform
import sys
import time
import timeit
from importlib.metadata import version
from pathlib import Path

import jiter
import orjson
import pandas
import polars
import regex
import tiktoken

here = Path(__file__).parent
shop = here.parent / "shop"
sys.path.insert(0, str(here / "vendor" / "minbpe-1acefe8"))
from minbpe import GPT4Tokenizer  # noqa: E402  Karpathy's tokenizer, pure Python; it reads GPT-4's token list from tiktoken
from minbpe.regex import GPT4_SPLIT_PATTERN  # noqa: E402


def best(call, number=1):
    """Seconds for one call: the best of five rounds, so that a busy moment on the laptop does not count."""
    return min(timeit.repeat(call, number=number, repeat=5)) / number


raw = (shop / "emails.json").read_bytes()
emails = json.loads(raw)
texts = [f"{email['subject']}\n\n{email['body']}" for email in emails]
orders = json.loads((shop / "orders.json").read_text())

# 1. JSON: read the inbox's file, 200 emails, and write it back.
assert orjson.loads(raw) == jiter.from_json(raw) == emails
reading = {"json": best(lambda: json.loads(raw), 200), "orjson": best(lambda: orjson.loads(raw), 200), "jiter": best(lambda: jiter.from_json(raw), 200)}
writing = {"json": best(lambda: json.dumps(emails), 200), "orjson": best(lambda: orjson.dumps(emails), 200)}


# 2. A table: how many orders have each status, at the shop's size and at a thousand times it. First
# from the list of orders, as a Python program holds them, then the counting alone, on a table built before.
def table(rows, library):
    return pandas.DataFrame(rows) if library == "pandas" else polars.from_dicts(rows, infer_schema_length=None)


def per_status(frame, library):
    return frame.groupby("status").size().to_dict() if library == "pandas" else dict(frame.group_by("status").len().iter_rows())


sizes = {"134 orders": (orders, 50), "134,000 orders": (orders * 1000, 1)}
built = {size: {library: table(rows, library) for library in ("pandas", "polars")} for size, (rows, _) in sizes.items()}
assert per_status(built["134 orders"]["pandas"], "pandas") == per_status(built["134 orders"]["polars"], "polars")
tables = {size: {library: {"from the list": best(lambda: per_status(table(rows, library), library), number),
                           "counting alone": best(lambda: per_status(built[size][library], library), number * 10)}
                 for library in ("pandas", "polars")} for size, (rows, number) in sizes.items()}

# 3. Tokens: GPT-4's tokenizer in pure Python (minbpe) and in Rust (tiktoken), on the 200 emails.
started = time.perf_counter()
python_bpe = GPT4Tokenizer()  # it rebuilds GPT-4's 100,000 merges in Python first
python_setup = time.perf_counter() - started
rust_bpe = tiktoken.get_encoding("cl100k_base")
ids = [rust_bpe.encode(text) for text in texts]
assert [python_bpe.encode(text) for text in texts] == ids  # the same tokens, every one of them
tokens = sum(map(len, ids))
tokenizing = {"minbpe": best(lambda: [python_bpe.encode(text) for text in texts]), "tiktoken": best(lambda: [rust_bpe.encode(text) for text in texts], 20)}

# 4. Crossing: the same tokens asked for one word-sized chunk at a time, then one email at a time.
chunks = [chunk for text in texts for chunk in regex.findall(GPT4_SPLIT_PATTERN, text)]
assert [token for chunk in chunks for token in rust_bpe.encode(chunk)] == [token for email in ids for token in email]  # the same work
crossing = {"tiktoken, a call a chunk": best(lambda: [rust_bpe.encode(chunk) for chunk in chunks], 5) / tokens,
            "tiktoken, a call an email": tokenizing["tiktoken"] / tokens}
# And a model's reply as it streams in: one small JSON event per token, read one at a time or all at once.
deltas = [orjson.dumps({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": rust_bpe.decode([token])}}) for email in ids for token in email]
stream = b"[" + b",".join(deltas) + b"]"
assert [json.loads(delta) for delta in deltas] == orjson.loads(stream)
streaming = {"json, a call an event": best(lambda: [json.loads(delta) for delta in deltas]) / len(deltas),
             "orjson, a call an event": best(lambda: [orjson.loads(delta) for delta in deltas]) / len(deltas),
             "json, one call for all": best(lambda: json.loads(stream)) / len(deltas),
             "orjson, one call for all": best(lambda: orjson.loads(stream)) / len(deltas)}

result = {
    "python": platform.python_version(), "versions": {name: version(name) for name in ("orjson", "jiter", "pandas", "polars", "tiktoken", "regex")},
    "emails": len(emails), "email_bytes": len(raw), "orders": len(orders), "tokens": tokens, "chunks": len(chunks), "events": len(deltas),
    "reading": reading, "writing": writing, "tables": tables,
    "minbpe_setup": python_setup, "tokenizing": tokenizing, "crossing": crossing, "streaming": streaming,
}
(here / "measure.json").write_text(json.dumps(result, indent=1) + "\n")
ms, us = (lambda s: f"{s * 1000:.2f} ms"), (lambda s: f"{s * 1e6:.2f} µs")
print(f"Reading 200 emails ({len(raw):,} bytes): json {ms(reading['json'])}, orjson {ms(reading['orjson'])}, jiter {ms(reading['jiter'])}")
print(f"Writing them: json {ms(writing['json'])}, orjson {ms(writing['orjson'])}")
for size, times in tables.items():
    print(f"Orders per status, {size}: " + ", ".join(f"{library} {ms(t['from the list'])} from the list, {ms(t['counting alone'])} counting alone" for library, t in times.items()))
print(f"{tokens:,} GPT-4 tokens: minbpe {tokenizing['minbpe']:.2f} s (after {python_setup:.1f} s to set up), tiktoken {ms(tokenizing['tiktoken'])}")
print(f"A token, crossing into Rust once a chunk ({len(chunks):,} calls): {us(crossing['tiktoken, a call a chunk'])}; once an email (200 calls): {us(crossing['tiktoken, a call an email'])}")
print("An event of a streamed reply: " + ", ".join(f"{name} {us(seconds)}" for name, seconds in streaming.items()))

# What the video says: the Rust-built libraries are faster here, the tokens are the same, and many
# small crossings cost more than a few big ones.
assert reading["orjson"] < reading["json"] and tokenizing["tiktoken"] < tokenizing["minbpe"]
assert crossing["tiktoken, a call a chunk"] > crossing["tiktoken, a call an email"]
assert streaming["orjson, a call an event"] > streaming["orjson, one call for all"]
# And Polars counts a big table faster than pandas, while building that table from Python's own objects costs far more than the counting.
big = tables["134,000 orders"]
assert big["polars"]["counting alone"] < big["pandas"]["counting alone"] and big["polars"]["from the list"] > 10 * big["polars"]["counting alone"]
