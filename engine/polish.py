"""LLM post-editing: turns a raw transcript into the text the user meant to type.

Two latency tricks:
- The system prompt (rules + vocabulary + examples) is the same for every request,
  so its cache is computed once and kept on disk; each request only prefills the
  transcript, and loading the model again after an idle unload reads the file back.
- Prompt-lookup decoding: the edited text mostly copies the transcript, so each step
  guesses the next tokens by finding the latest generated n-gram in the transcript and
  verifies the whole guess in one forward pass. Greedy, so the output is the same as
  plain decoding; only the number of forward passes changes.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Callable

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import ArraysCache, load_prompt_cache, make_prompt_cache, save_prompt_cache

from config import local_model

log = logging.getLogger("kaikou")
_SPLIT = "⁣SPLIT⁣"


@dataclass
class PolishResult:
    text: str
    prefill_s: float
    gen_s: float
    tokens: int
    steps: int = 0
    complete: bool = True  # False if stopped early or hit the length cap
    stopped: bool = False  # should_stop() asked us to give up


class Polisher:
    def __init__(self, model_path: str, system_prompt: str, max_tokens: int = 2048,
                 draft_len: int = 4, prior_draft_len: int = 12, lookup: bool = True,
                 extra_prompts: dict[str, str] | None = None, cache_dir: str | None = None,
                 on_demand: tuple[str, ...] = ()):
        """Holds the settings only; the weights come with load() (or the first polish)
        and go with unload(). With `cache_dir`, each system prompt's prefilled cache is
        also kept on disk, so loading again reads it back (about a second) instead of
        prefilling thousands of tokens (tens of seconds). Prompts named in `on_demand`
        are read from that file each time they are used and never stay in memory."""
        self.model_path = model_path
        self.model = self.tok = None
        self.max_tokens = max_tokens
        self.draft_len = draft_len
        self.prior_draft_len = prior_draft_len
        self.lookup = lookup
        self.cache_dir = cache_dir
        self.on_demand = set(on_demand) if cache_dir else set()
        self._prompts = {**(extra_prompts or {}), "default": system_prompt}
        self._caches: dict[str, list] = {}
        self._have: dict[str, str | None] = {}  # key of the prompt each usable cache was built from

    # ---------- loading ----------

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def load(self) -> None:
        """Weights, then the cached prompts: from disk when a file exists, even one built
        from an older prompt (a dictation never waits for a rebuild; refresh() brings it
        up to date later), prefilled now only when there is none."""
        if self.model is not None:
            return
        self.model, self.tok = load(local_model(self.model_path))
        self.eos = set(getattr(self.tok, "eos_token_ids", None) or [self.tok.eos_token_id])
        self._suffix_tpl = self._render("", _SPLIT).split(_SPLIT)[1]
        self.hybrid = any(isinstance(c, ArraysCache) for c in make_prompt_cache(self.model))
        for name in self._prompts:
            self._have[name] = self._disk_key(name)
            if name in self.on_demand:
                continue
            cache = self._from_disk(name)
            if cache is None:
                self._store(name, self._prefill(self._prompts[name]), self._key(name))
            else:
                self._caches[name] = cache

    def unload(self) -> None:
        """Drops the weights and the prompt caches; the caller frees MLX's buffers."""
        self.model = self.tok = None
        self._caches = {}

    def stale(self) -> list[str]:
        """Prompts whose usable cache was built from a different text (or is missing)."""
        return [n for n in self._prompts if self._have.get(n) != self._key(n)]

    def has_disk_cache(self) -> bool:
        return all(self._disk_key(n) for n in self._prompts)

    def refresh(self, should_stop=None) -> bool:
        """Rebuilds the stale caches; False if `should_stop` interrupted it."""
        self.load()
        for name in self.stale():
            cache = self._prefill(self._prompts[name], should_stop)
            if cache is None:
                return False
            self._store(name, cache, self._key(name))
        return True

    # ---------- prompt / cache ----------

    def _render(self, system: str, user: str) -> str:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        try:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def set_system_prompt(self, system_prompt: str, name: str = "default", should_stop=None) -> bool:
        """Prefills and keeps the cache for one system prompt; several can coexist.
        Returns False (keeping the old prompt and cache) if `should_stop` interrupts the
        prefill. While the model is not loaded only the text is kept: no model is loaded
        for it, and refresh() rebuilds the cache the next time one is."""
        if self.model is None:
            self._prompts[name] = system_prompt
            return True
        cache = self._prefill(system_prompt, should_stop)
        if cache is None:
            return False
        self._prompts[name] = system_prompt
        self._store(name, cache, self._key(name))
        return True

    def _prefill(self, system_prompt: str, should_stop=None):
        prefix = self._render(system_prompt, _SPLIT).split(_SPLIT)[0]
        prefix_ids = self.tok.encode(prefix, add_special_tokens=False)
        cache = make_prompt_cache(self.model)
        ids = mx.array(prefix_ids)
        for i in range(0, len(prefix_ids), 512):
            if should_stop and should_stop():
                return None
            self.model(ids[i : i + 512][None], cache=cache)
            mx.eval([c.state for c in cache])
        return cache

    def _key(self, name: str) -> str:
        """Model and prompt text. A file made by another model is never used; one made
        from another text is (see load)."""
        digest = lambda text: hashlib.sha256(text.encode()).hexdigest()[:32]
        return f"{digest('1 ' + self.model_path)}:{digest(self._prompts[name])}"

    def _file(self, name: str) -> str:
        return os.path.join(self.cache_dir, f"{name}.safetensors")

    def _disk_key(self, name: str) -> str | None:
        """Key of the prompt the file on disk was built from; None without a file."""
        if not self.cache_dir or not os.path.exists(self._file(name)):
            return None
        try:
            with open(self._file(name) + ".key", encoding="utf-8") as f:
                key = f.read().strip()
        except OSError:
            return None
        return key if key.split(":")[0] == self._key(name).split(":")[0] else None

    def _from_disk(self, name: str):
        if not self._disk_key(name):
            return None
        try:
            cache = load_prompt_cache(self._file(name))
            mx.eval([c.state for c in cache])
            return cache
        except Exception:
            log.exception("prompt cache %s unreadable; rebuilding", name)
            self._have[name] = None
            return None

    def _store(self, name: str, cache, key: str) -> None:
        if self.cache_dir:
            try:
                os.makedirs(self.cache_dir, exist_ok=True)
                tmp = os.path.join(self.cache_dir, f"{name}.tmp.safetensors")
                save_prompt_cache(tmp, cache)
                if os.path.exists(self._file(name) + ".key"):
                    os.unlink(self._file(name) + ".key")  # never a new key beside an old file
                os.replace(tmp, self._file(name))
                with open(self._file(name) + ".key", "w", encoding="utf-8") as f:
                    f.write(key)
            except Exception:
                log.exception("could not save prompt cache %s; keeping it in memory", name)
                self._caches[name] = cache
                self._have[name] = key
                return
        if name not in self.on_demand:
            self._caches[name] = cache
        self._have[name] = key

    def _fresh_cache(self, name: str = "default"):
        if name not in self._caches:
            # An on-demand prompt: the file is a private copy already.
            cache = self._from_disk(name)
            if cache is not None:
                return cache
            self._store(name, self._prefill(self._prompts[name]), self._key(name))
            if name not in self._caches:
                return self._from_disk(name)
        fresh = make_prompt_cache(self.model)
        for new, old in zip(fresh, self._caches[name]):
            _copy_into(new, old)
        return fresh

    # ---------- generation ----------

    def polish(self, user_message: str, source: str | None = None, prior: str | None = None,
               should_stop: Callable[[], bool] | None = None, prompt: str = "default") -> PolishResult:
        """`source` is the transcript the output mostly copies; `prior` is an earlier
        post-edit of a prefix of it (made while the user was still talking), which is
        the best draft for the opening of the output. `should_stop` aborts early."""
        self.load()
        ids = self.tok.encode(user_message + self._suffix_tpl, add_special_tokens=False)
        src = self.tok.encode(source if source is not None else user_message, add_special_tokens=False)
        sources = [(src, self.draft_len)]
        if prior:
            sources.insert(0, (self.tok.encode(prior, add_special_tokens=False), self.prior_draft_len))
        # Edits never grow much: logged outputs stay under 1.18x the transcript tokens.
        limit = min(self.max_tokens, int(1.3 * len(src)) + 32)
        cache = self._fresh_cache(prompt)
        t0 = time.perf_counter()
        logits = self.model(mx.array(ids)[None], cache=cache)
        y = int(mx.argmax(logits[0, -1]).item())
        t1 = time.perf_counter()
        out: list[int] = []
        steps = 0
        complete = True
        stopped = False
        while y not in self.eos:
            if should_stop and should_stop():
                complete, stopped = False, True
                break
            if len(out) >= limit:
                complete = False
                break
            out.append(y)
            draft = self._propose(out, sources) if self.lookup else []
            draft = draft[: max(0, limit - len(out))]
            snap = _snapshot(cache) if draft else None
            logits = self.model(mx.array([y] + draft)[None], cache=cache)
            preds = mx.argmax(logits[0], axis=-1).tolist()
            steps += 1
            n = 0
            while n < len(draft) and draft[n] == preds[n] and draft[n] not in self.eos:
                n += 1
            if n < len(draft):
                _rollback(cache, snap, len(draft) - n)
                if snap["arrays"]:  # recurrent layers cannot be trimmed: replay accepted tokens
                    self.model(mx.array([y] + draft[:n])[None], cache=cache)
            out.extend(draft[:n])
            y = preds[n]
        text = self.tok.decode(out)
        text = re.sub(r"^\s*<think>.*?</think>\s*", "", text, flags=re.S).strip()
        return PolishResult(text=text, prefill_s=t1 - t0, gen_s=time.perf_counter() - t1,
                            tokens=len(out), steps=steps, complete=complete, stopped=stopped)

    def _propose(self, out: list[int], sources: list[tuple[list[int], int]]) -> list[int]:
        """Continuation of the latest output n-gram inside a draft source."""
        min_n = 2 if self.hybrid else 1  # a rejected guess costs a replay on hybrid models
        for src, length in sources:
            for n in (4, 3, 2, 1):
                if n < min_n or len(out) < n:
                    continue
                key = out[-n:]
                # Prefer the latest occurrence so repeated phrases track the current position.
                for i in range(len(src) - n, -1, -1):
                    if src[i : i + n] == key:
                        draft = src[i + n : i + n + length]
                        if draft:
                            return draft
                        break
        return []


def _copy_into(new, old) -> None:
    """Gives `new` the state of `old` without sharing anything that gets mutated."""
    if isinstance(old, ArraysCache):
        new.cache = list(old.cache)
        new.left_padding, new.lengths = old.left_padding, old.lengths
    elif hasattr(old, "offset") and getattr(old, "keys", None) is not None:
        off = old.offset
        # Sliced to the offset, so the first update reallocates instead of writing in place.
        new.keys, new.values, new.offset = old.keys[..., :off, :], old.values[..., :off, :], off
    else:
        new.state = old.state


def _snapshot(cache) -> dict:
    return {"arrays": [(c, list(c.cache)) for c in cache if isinstance(c, ArraysCache)],
            "offsets": [(c, c.offset) for c in cache if not isinstance(c, ArraysCache)]}


def _rollback(cache, snap: dict, rejected: int) -> None:
    if snap["arrays"]:
        # Undo the whole verification step; the caller replays the accepted part.
        for c, saved in snap["arrays"]:
            c.cache = list(saved)
        for c, off in snap["offsets"]:
            c.trim(c.offset - off)
    else:
        for c, _ in snap["offsets"]:
            c.trim(rejected)
