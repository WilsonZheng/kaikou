"""End-to-end protocol test with a fake pipeline (no models)."""
import asyncio
import base64
import json
import os
import sys
import tempfile
import time
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import server  # noqa: E402


class FakePipeline:
    slack = None

    first_build = False  # the post-editor's prompts were never built: load at startup

    def __init__(self, cfg, lexicon, status=lambda s: None, history_dir="", busy=lambda: False):
        self.recognized = []
        self.loaded = False
        self.events = []
        FakePipeline.last = self

    def needs_first_build(self):
        return self.first_build

    def load_models(self):
        if not self.loaded:
            self.events.append("load")
        self.loaded = True

    def unload_models(self):
        self.events.append("unload")
        self.loaded = False

    def prompts_stale(self):
        return False

    def session_terms(self, window_context):
        return ["Hoffman"] if "Hoffman" in window_context else []

    def warmup(self):
        self.load_models()

    def recognize_segment(self, session, audio):
        assert self.loaded, "recognized before the models were loaded"
        self.recognized.append(len(audio))
        return f"seg{len(self.recognized)}", 0.01

    def advance_chunks(self, session, should_stop=None):
        session.edited.append("chunk")

    def lexicon_changed(self, path):
        return False

    def touch(self):
        self.events.append("touch")

    def finalize(self, session):
        assert self.loaded, "finalized before the models were loaded"
        from pipeline import session_terms
        parts = [f.result()[0] for _, _, f in session.segments]
        return {"text": " ".join(parts + [f"tail({session.n})"]), "raw": ",".join(session.edited),
                "timings": {"terms": session_terms(session)}}


class DeadlockTest(unittest.TestCase):
    def test_background_edit_never_waits_for_queued_segments(self):
        """Regression: advance_chunks ran on the GPU thread and blocked on a segment
        future queued behind it, freezing the engine for good."""
        import concurrent.futures as cf
        import types
        from pipeline import Pipeline
        p = Pipeline.__new__(Pipeline)
        pending = cf.Future()  # never completes, like a job queued behind us
        s = types.SimpleNamespace(segments=[(0, 1, pending)], chunked=0, pending="", edited=[], continues=[],
                                  app_name="", chunk_timings={})
        done = []
        t = __import__("threading").Thread(target=lambda: (p.advance_chunks(s), done.append(True)))
        t.start(); t.join(2)
        self.assertTrue(done, "advance_chunks blocked on an unfinished segment")
        self.assertEqual(s.chunked, 0)


class ServerProtocolTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.sock = os.path.join(self.tmp, "e.sock")
        server.Pipeline = FakePipeline
        server._limit_memory = lambda: None
        FakePipeline.first_build = False

    def _config(self, **cfg):
        with open(os.path.join(self.tmp, "config.json"), "w") as f:
            json.dump({"agent_learning": False, **cfg}, f)

    async def _dictate(self, reader, writer, sid):
        self.send(writer, {"type": "begin", "id": sid})
        pcm = (np.full(1600, 0.1, np.float32) * 32767).astype("<i2").tobytes()
        self.send(writer, {"type": "audio", "id": sid, "pcm16": base64.b64encode(pcm).decode()})
        self.send(writer, {"type": "end", "id": sid})
        return await self._read(reader, "result")

    async def _client(self, srv):
        for _ in range(100):
            if os.path.exists(self.sock):
                break
            await asyncio.sleep(0.02)
        reader, writer = await asyncio.open_unix_connection(self.sock)
        return reader, writer

    async def _read(self, reader, kind, timeout=5):
        end = time.time() + timeout
        while time.time() < end:
            msg = json.loads(await asyncio.wait_for(reader.readline(), timeout))
            if msg["type"] == kind:
                return msg
        raise TimeoutError(kind)

    def send(self, writer, msg):
        writer.write((json.dumps(msg) + "\n").encode())

    def test_round_trip_with_segments_and_cancel(self):
        async def run():
            srv = server.Server(self.sock, self.tmp)
            task = asyncio.ensure_future(srv.run())
            reader, writer = await self._client(srv)
            ready = await self._read(reader, "status")
            while not ready["ready"]:
                ready = await self._read(reader, "status")

            # 18 s of speech, a pause, 3 s more: one background segment + tail.
            t = np.arange(18 * 16000) / 16000
            speech = (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
            audio = np.concatenate([speech, np.zeros(16000, np.float32), speech[: 3 * 16000]])
            self.send(writer, {"type": "begin", "id": "a", "app": "x", "app_name": "X", "context": "@Hoffman"})
            for i in range(0, len(audio), 1600):
                pcm = (audio[i:i + 1600] * 32767).astype("<i2").tobytes()
                self.send(writer, {"type": "audio", "id": "a", "pcm16": base64.b64encode(pcm).decode()})
            self.send(writer, {"type": "end", "id": "a"})
            res = await self._read(reader, "result")
            self.assertEqual(res["id"], "a")
            self.assertTrue(res["text"].startswith("seg1 tail("), res["text"])
            self.assertIn("after_release", res["timings"])
            self.assertEqual(res["raw"], "chunk", "background edit ran")
            self.assertEqual(res["timings"]["terms"], ["Hoffman"], "context terms reach the pipeline")

            # Cancelled sessions produce nothing.
            self.send(writer, {"type": "begin", "id": "b"})
            self.send(writer, {"type": "cancel", "id": "b"})
            self.send(writer, {"type": "end", "id": "b"})
            self.send(writer, {"type": "hello"})
            msg = await self._read(reader, "status")
            self.assertTrue(msg["ready"])

            hist = os.path.join(self.tmp, "history")
            self.assertTrue(any(f.endswith(".jsonl") for f in os.listdir(hist)))
            writer.close()
            task.cancel()

        asyncio.run(run())

    def test_models_load_with_a_dictation_and_unload_when_idle(self):
        async def run():
            self._config(idle_unload_s=0.3, keep_warm_s=0.1)
            srv = server.Server(self.sock, self.tmp)
            task = asyncio.ensure_future(srv.run())
            reader, writer = await self._client(srv)
            ready = await self._read(reader, "status")
            while not ready["ready"]:
                ready = await self._read(reader, "status")
            p = FakePipeline.last
            self.assertFalse(p.loaded, "nothing is loaded before the first dictation")
            await asyncio.sleep(3.5)                     # a watcher tick while unloaded
            self.assertEqual(p.events, [], "idle: no load and no keep-warm touch")

            res = await self._dictate(reader, writer, "a")
            self.assertTrue(res["text"].startswith("tail("))
            self.assertEqual(p.events[0], "load")
            for _ in range(80):                          # the watcher looks every 3 s
                if "unload" in p.events:
                    break
                await asyncio.sleep(0.1)
            self.assertFalse(p.loaded, "unloaded after the idle time")
            self.send(writer, {"type": "hello"})
            self.assertTrue((await self._read(reader, "status"))["ready"], "still ready while unloaded")

            await self._dictate(reader, writer, "b")     # and loaded again by the next one
            self.assertEqual([e for e in p.events if e != "touch"], ["load", "unload", "load"])
            writer.close()
            task.cancel()

        asyncio.run(run())

    def test_models_stay_loaded_when_idle_unload_is_off(self):
        async def run():
            self._config(idle_unload_s=0)
            srv = server.Server(self.sock, self.tmp)
            task = asyncio.ensure_future(srv.run())
            reader, writer = await self._client(srv)
            ready = await self._read(reader, "status")
            while not ready["ready"]:
                ready = await self._read(reader, "status")
            p = FakePipeline.last
            self.assertTrue(p.loaded, "loaded at startup")
            srv.last_used -= 3600
            await asyncio.sleep(3.5)
            self.assertTrue(p.loaded)
            self.assertNotIn("unload", p.events)
            writer.close()
            task.cancel()

        asyncio.run(run())

    def test_first_run_builds_the_prompts_at_startup(self):
        async def run():
            self._config(idle_unload_s=300)
            FakePipeline.first_build = True
            srv = server.Server(self.sock, self.tmp)
            task = asyncio.ensure_future(srv.run())
            reader, writer = await self._client(srv)
            ready = await self._read(reader, "status")
            while not ready["ready"]:
                ready = await self._read(reader, "status")
            self.assertTrue(FakePipeline.last.loaded)
            writer.close()
            task.cancel()

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
