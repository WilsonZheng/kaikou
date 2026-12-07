# Kaikou — notes for agents

Personal macOS dictation app (Chinese-English). `README.md` is the user guide (Chinese);
`docs/DESIGN.md` has every design decision with its measurement. Read the section you
are about to change first.

## Layout

- `app/` — Swift menu-bar app (hotkey, recorder, HUD, paste, panel). Starts the engine as
  a child process and talks to it over a Unix socket (protocol at the top of
  `engine/server.py`).
- `engine/` — Python + MLX: `server.py` (socket, GPU queue, idle watcher), `pipeline.py`
  (recognize, fix vocabulary, post-edit), `asr.py` (Qwen3-ASR), `polish.py` (Qwen3-8B
  post-editor), `outline.py` (optional cloud outline for long dictations), `config.py` (defaults; `config.json` in the support folder overrides).
- `scripts/` — `install.sh`, `build_app.sh`, `kaikou-ensure`, `live-test/`.
- Personal data is never in the repo: `~/Library/Application Support/Kaikou/`
  (`lexicon.json`, `learned.json`, `config.json`, `history/`, `prompt-cache/`, `venv/`,
  `engine/`). Logs: `~/Library/Logs/Kaikou/engine.log` (never contains dictated text).

## Checks

```bash
~/Library/Application\ Support/Kaikou/venv/bin/python -m unittest discover engine/tests
swift test --package-path app          # only when app/ changed
```

Engine tests use fake models and take about 10 s. There is no linter configured.

## Install and restart

```bash
./scripts/install.sh          # copies engine/*.py to the support folder; keeps the app
./scripts/install.sh --app    # also rebuilds and replaces ~/Applications/Kaikou.app
```

Without `--app` the app is left alone (replacing it changes its signature and macOS drops
its Microphone and Accessibility grants), so restart the engine afterwards: menu bar,
"重启引擎", or quit and start Kaikou. Start it from an Orca terminal
(`~/.local/bin/kaikou-ensure`), which lends it Accessibility on this managed Mac.
`install.sh` copies from the checkout it is run in: uncommitted work in another checkout
is not included, and installing from an older tree removes newer installed code.

## Memory behaviour (see "Memory" in docs/DESIGN.md)

The engine holds no model while idle (about 0.3 GB). A dictation's `begin` loads both
models (about 3-4 s, behind the speech; about 8 GB loaded) and the watcher in
`server.py` unloads them after `idle_unload_s` without a dictation.

| `config.json` key | Default | Meaning |
|---|---|---|
| `idle_unload_s` | 300 | Seconds without a dictation before the models are released; 0 keeps them loaded from launch (the behaviour before 2026-12-08). |
| `keep_warm_s` | 45 | Interval of the keep-warm touch; it only runs while the models are loaded. |
| `llm_model` | `mlx-community/Qwen3-8B-4bit` | Post-editor. Smaller ones were measured and lost (Model choice in DESIGN.md). |
| `polish` | true | false: recognizer only, about 2.5 GB loaded. |

Rules to keep when changing the engine:

- Nothing in the background may load a model: no load at launch (except the first run,
  when `prompt-cache/` is empty), no keep-warm touch, lexicon reload or learning job
  that calls `load_models`. Only `begin` does.
- The post-editor's prefilled system prompts live in
  `~/Library/Application Support/Kaikou/prompt-cache/`. Without them a load takes 40 s
  instead of 3. A file built from an older prompt text is still loaded (a dictation never
  waits for a rebuild); the watcher rebuilds it after the dictation.
- Measure memory with `top -l 1 -pid <engine pid> -stats mem` (includes compressed
  memory; `ps` RSS does not). Run one engine at a time: two copies are 16 GB.
- To measure latency, stream a WAV from `history/audio/` at real speed over the socket
  and read `after_release` in the result (or `Kaikou --transcribe --realtime a.wav`).

## Outline pass (see "Outline pass for long dictations" in docs/DESIGN.md)

The only step that can leave the machine, and off by default. `engine/outline.py` asks
Claude Haiku to regroup a dictation of 60 s or more into a lead-in plus numbered groups;
`Pipeline.finalize` starts the request when the transcript exists and keeps the local
result unless the outline arrives in time and passes `guard.check_outline`.

| `config.json` key | Default | Meaning |
|---|---|---|
| `outline` | false | true sends long dictations' transcripts to the Anthropic API. |
| `outline_model` | `claude-haiku-5-5` | Model for the outline. |
| `outline_min_seconds` / `outline_min_chars` | 60 / 150 | Shorter dictations are never sent. |
| `outline_timeout_s` | 8 | Past this the local result is used. |

Rules to keep:

- It needs both `"outline": true` and a key stored for Kaikou (Keychain item
  `kaikou-anthropic`, or `KAIKOU_ANTHROPIC_API_KEY`). Never read `ANTHROPIC_API_KEY`.
- Only the transcript, the mishearing hints that occur in it and the user's example
  pairs are sent: never the vocabulary list, the audio or the text near the cursor.
- The local post-edit always runs too, and history keeps it as `text_local`.
- Tests use a fake client (`OutlineTest` in `engine/tests/test_units.py`); no test may
  call the API.

## Git

Personal repository: commits use the personal identity and the `github.com-personal`
remote; work lands on `main` directly (no pull requests). Commit messages are in English.
