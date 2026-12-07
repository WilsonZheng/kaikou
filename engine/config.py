"""Engine settings; `config.json` in the support directory overrides the defaults."""

from __future__ import annotations

import json
import os

DEFAULTS = {
    "asr_model": "mlx-community/Qwen3-ASR-1.7B-8bit",
    "llm_model": "mlx-community/Qwen3-8B-4bit",
    "polish": True,
    "hotwords_max": 300,
    "incremental": True,
    "chunked": True,
    "background_beams": 4,
    "segment": {"min_segment_s": 16.0, "max_segment_s": 28.0, "min_pause_s": 0.45},
    "keep_history": True,
    "keep_warm_s": 45,            # touch interval while the models are loaded
    # Models are released after this many seconds without a dictation and loaded again
    # when the next one starts (hidden behind the speech). 0 keeps them loaded for good.
    "idle_unload_s": 300,
    "audio_keep_days": 30,        # recorded audio; the text history is kept
    "learned_stale_days": 60,     # one-off corrections that never came back
    "context_terms": True,        # bias each dictation toward names in recent use
    "agent_context": True,        # ...including Claude Code sessions active lately
    "agent_context_minutes": 30,
    "slack_context": True,        # ...and who you talked to on Slack (needs agent-slack)
    "slack_context_days": 2,
    "slack_refresh_hours": 4,     # sooner (30 min) after a dictation into Slack
    "agent_learning": True,       # learn from fixes made before sending to Claude Code
    # Long dictations regrouped into an outline by Claude (outline.py). Off by default:
    # it sends that dictation's transcript to the Anthropic API and needs the user's key.
    "outline": False,
    "outline_model": "claude-haiku-5-5",
    "outline_min_seconds": 60,    # shorter dictations are rarely a list of points
    "outline_min_chars": 150,
    "outline_timeout_s": 8,       # past this the local result is used
}


def local_model(model_id: str) -> str:
    """The downloaded snapshot's folder, so loading a model never waits for the network;
    the id itself when it is not downloaded yet (or is already a path)."""
    if os.path.exists(model_id):
        return model_id
    try:
        from huggingface_hub import snapshot_download
        return snapshot_download(model_id, local_files_only=True)
    except Exception:
        return model_id


def load_config(support: str) -> dict:
    cfg = json.loads(json.dumps(DEFAULTS))
    path = os.path.join(support, "config.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            user = json.load(f)
        for k, v in user.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    return cfg
