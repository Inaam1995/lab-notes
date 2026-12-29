# Lab Notes

The code from *Lab Notes*, a series of animated videos [on YouTube](https://www.youtube.com/@jiddatlabs) by [Jiddat Labs](https://jiddatlabs.com). Each video tests one claim about AI by building something and measuring it. Its folder here has the programs, the data they use, and what their last run saved, which is where the numbers in the video come from.

| Episode | Title | Code |
|---|---|---|
| 1 | Rust vs Python for AI: should you rewrite your Python? | [N9-rust-or-python](N9-rust-or-python/) |

A folder is named after the video's place in our plan, so its number isn't the episode's.

Oak & Wick, the shop whose emails and orders are in `shop/`, is made up. It comes from *AI Agents from Scratch*, our free course, whose code has [a repository of its own](https://github.com/Inaam1995/ai-agents-from-scratch).

## Run the code

Everything runs in Docker, so you need Docker and nothing else (Docker Desktop on a Mac or Windows). In this folder:

```sh
docker compose run --rm rust python N9-rust-or-python/measure.py
```

The first run builds the image, about 2.4 GB. Each folder's README says what to run, what it needs, and what the last run showed.

## Sign in to Claude

Only the programs that call Claude need this, and each folder's README says which do. They use the Claude Agent SDK, signed in with a Claude subscription. No API key is involved. Sign in once:

```sh
cp .env.example .env
docker compose run --rm rust claude setup-token
```

Open the link it prints and approve. The browser shows a code: paste it back into the terminal, which then prints the token. Put the token, not the browser's code, in `.env` as `CLAUDE_CODE_OAUTH_TOKEN=...`. It lasts a year. Treat it as a password.

Signing in with a subscription is meant for your own work on your own computer. Anthropic's terms say that a product you build for other people must use an API key instead, and must not pass your subscription sign-in on to them.

## Found a mistake?

If something here is wrong, or no longer runs, please open an issue.
