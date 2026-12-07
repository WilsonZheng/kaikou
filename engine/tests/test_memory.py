"""Models out of memory when idle: lazy loading and the on-disk prompt caches (no real models)."""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import asr  # noqa: E402
import polish  # noqa: E402
from polish import Polisher  # noqa: E402


class _Tok:
    eos_token_id = 0

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **_):
        return f"<s>{msgs[0]['content']}</s><u>{msgs[1]['content']}</u><a>"

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


class FakePolisher(Polisher):
    """The real bookkeeping with the model, the prefill and the files replaced."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.prefilled = []

    def _prefill(self, system_prompt, should_stop=None):
        if should_stop and should_stop():
            return None
        self.prefilled.append(system_prompt)
        return [system_prompt]


class PromptCacheTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.saved = (polish.load, polish.make_prompt_cache, polish.save_prompt_cache, polish.load_prompt_cache,
                      polish.mx.eval)
        self.loads = 0

        def load(path):
            self.loads += 1
            return object(), _Tok()

        def save(path, cache):
            with open(path, "w", encoding="utf-8") as f:
                f.write(cache[0])

        class Loaded:
            def __init__(self, text):
                self.state, self.text = None, text

        def read(path):
            with open(path, encoding="utf-8") as f:
                return [Loaded(f.read())]

        polish.load, polish.make_prompt_cache = load, lambda model: []
        polish.save_prompt_cache, polish.load_prompt_cache, polish.mx.eval = save, read, lambda *a: None

    def tearDown(self):
        (polish.load, polish.make_prompt_cache, polish.save_prompt_cache, polish.load_prompt_cache,
         polish.mx.eval) = self.saved

    def make(self, system="rules v1", model="m"):
        return FakePolisher(model, system, extra_prompts={"minimal": "min v1"}, cache_dir=self.dir,
                            on_demand=("minimal",))

    def test_nothing_is_loaded_until_asked(self):
        p = self.make()
        self.assertFalse(p.loaded)
        self.assertEqual(self.loads, 0)
        self.assertFalse(p.has_disk_cache())

    def test_first_load_prefills_and_saves_then_a_reload_reads_the_file(self):
        p = self.make()
        p.load()
        self.assertEqual(p.prefilled, ["rules v1"], "the on-demand prompt is not built while loading")
        self.assertEqual(p.stale(), ["minimal"])
        self.assertTrue(p.refresh())
        self.assertEqual(p.prefilled, ["rules v1", "min v1"])
        self.assertEqual(p.stale(), [])
        self.assertNotIn("minimal", p._caches, "the on-demand cache does not stay in memory")
        self.assertTrue(p.has_disk_cache())

        p.unload()
        self.assertFalse(p.loaded)
        self.assertEqual(p._caches, {})
        p.load()
        self.assertEqual(p.prefilled, ["rules v1", "min v1"], "read back from disk, not prefilled again")
        self.assertEqual(p._caches["default"][0].text, "rules v1")
        self.assertEqual(p._fresh_cache("minimal")[0].text, "min v1")
        self.assertEqual(p.stale(), [])

    def test_prompt_changed_while_unloaded_loads_the_old_cache_and_rebuilds_later(self):
        p = self.make()
        p.load(), p.refresh(), p.unload()
        self.assertTrue(p.set_system_prompt("rules v2"), "only the text is kept; no model is loaded")
        self.assertEqual(self.loads, 1)
        p.load()
        self.assertEqual(p._caches["default"][0].text, "rules v1", "a dictation never waits for a rebuild")
        self.assertEqual(p.stale(), ["default"])
        self.assertFalse(p.refresh(should_stop=lambda: True), "paused while someone is talking")
        self.assertEqual(p.stale(), ["default"])
        self.assertTrue(p.refresh())
        self.assertEqual(p._caches["default"], ["rules v2"])
        self.assertEqual(p.stale(), [])
        again = self.make("rules v2")
        again.load()
        self.assertEqual((again.prefilled, again.stale()), ([], []), "saved for the next start")

    def test_interrupted_rebuild_keeps_the_old_prompt(self):
        p = self.make()
        p.load()
        self.assertFalse(p.set_system_prompt("rules v2", should_stop=lambda: True))
        self.assertEqual(p._prompts["default"], "rules v1")
        self.assertEqual(p.stale(), ["minimal"])

    def test_a_file_from_another_model_is_never_used(self):
        p = self.make()
        p.load(), p.refresh()
        other = self.make(model="another")
        self.assertFalse(other.has_disk_cache())
        other.load()
        self.assertEqual(other.prefilled, ["rules v1"])

    def test_without_a_folder_everything_stays_in_memory(self):
        p = FakePolisher("m", "rules", extra_prompts={"minimal": "min"}, on_demand=("minimal",))
        p.load()
        self.assertEqual(sorted(p._caches), ["default", "minimal"])
        self.assertEqual(p.stale(), [])


class RecognizerLazyTest(unittest.TestCase):
    def test_hotwords_are_kept_without_a_model(self):
        calls = []
        saved, asr.load = asr.load, lambda path: calls.append(path)
        try:
            r = asr.Recognizer("some/model")
            r.set_hotwords(["Kafka", "Vello", "Orca", "Datadog"])
        finally:
            asr.load = saved
        self.assertFalse(r.loaded)
        self.assertEqual(calls, [])
        self.assertEqual(r.context, "Kafka, Vello, Orca, Datadog")
        self.assertTrue(r._leaked("Kafka, Vello, Orca, Datadog"))
        r.unload()
        self.assertFalse(r.loaded)


if __name__ == "__main__":
    unittest.main()
