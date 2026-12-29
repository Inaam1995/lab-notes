# The image the videos' Python runs in: Python and the packages in requirements.txt.
FROM python:3.13-slim AS examples
RUN useradd --create-home app
WORKDIR /app/examples
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    # Claude Code comes inside the SDK package. This makes it a command, for signing in.
    && ln -s "$(python -c 'import claude_agent_sdk, pathlib; print(pathlib.Path(claude_agent_sdk.__file__).parent / "_bundled" / "claude")')" /usr/local/bin/claude
USER app

# The examples image again, with Rust, for episode 1, which compares Rust and Python. Rust
# 1.100.1 comes from Rust's own image of that version, and gcc links what cargo builds. The Python
# packages are the Rust-backed ones the video measures, and pandas, which it measures one against.
# tiktoken's GPT-4 token list goes into the image, checked by the SHA-256 tiktoken itself expects,
# under the name tiktoken looks for, so nothing is downloaded at run time.
FROM examples AS rust
USER root
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev && rm -rf /var/lib/apt/lists/* && mkdir -p /opt/tiktoken
COPY --from=rust:1.100.1-slim-trixie /usr/local/cargo /usr/local/cargo
COPY --from=rust:1.100.1-slim-trixie /usr/local/rustup /usr/local/rustup
RUN pip install --no-cache-dir maturin==1.16.0 orjson==3.13.0 jiter==0.20.1 polars==2.2.0 pandas==3.1.2 tiktoken==0.14.0 regex==2026.12.10
ADD --chmod=644 --checksum=sha256:223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7 \
    https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken /opt/tiktoken/9b5ad71b2ce5302211f9c61530b329a4922fc6a4
# cargo keeps the crates it fetches in CARGO_HOME, which the app user can write.
ENV RUSTUP_HOME=/usr/local/rustup CARGO_HOME=/home/app/.cargo PATH=/usr/local/cargo/bin:$PATH TIKTOKEN_CACHE_DIR=/opt/tiktoken
USER app
