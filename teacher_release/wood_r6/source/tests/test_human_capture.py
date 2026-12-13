import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from mc_rl.agents import MacroAgent
from mc_rl.features import vector_size
from mc_rl.imitation import load_demos, train_bc
from mc_rl.macros import LEGACY_COUNT, MACROS, MACRO_INDEX, expand
from mc_rl.models import ActorCritic, load_checkpoint, save_checkpoint, to_tensors
from scripts.check_human_demo import inspect_demo
from scripts.collect_human import Capture, Controls


class HumanCaptureTest(unittest.TestCase):
    def test_controls(self):
        k = Controls()
        k.held.update(("w", "a"))
        self.assertEqual(k.next(), "forward_left")
        k.angle[0] = 20
        self.assertEqual([k.next(), k.next(), k.next()], ["turn_right", "forward_left", "fine_right"])
        k.clear()
        self.assertIsNone(k.next())

    def test_repeat(self):
        self.assertEqual(LEGACY_COUNT, 33)
        agent = MacroAgent("survive_day")
        for name in MACROS[LEGACY_COUNT:]:
            beat = expand(name, {"pitch": 0}, 8)
            self.assertEqual(len(agent._emit(beat, 1)), 8)
            self.assertEqual(len(agent._emit(beat, 8)), 1)
        np.testing.assert_allclose(expand("fine_down", {"pitch": 89}, 8)[0]["camera"]*8, [1, 0])

    def test_takeover_training_and_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            path = base / "old.pt"
            old = ActorCritic(vector_size(), LEGACY_COUNT, zero_level_mask=True)
            save_checkpoint(str(path), old)
            paths = []
            for seed in (7201, 7202):
                d = base / str(seed)
                c = Capture(d, "mock", "survive_day", seed, checkpoint=path)
                try:
                    c.start()
                    self.assertTrue(c.select())
                    self.assertLess(c.last["action"], LEGACY_COUNT)
                    pre = c.observation["vec"].copy()
                    self.assertTrue(c.select(MACRO_INDEX["fine_right"]))
                    self.assertTrue(c.select(MACRO_INDEX["strafe_left"]))
                finally:
                    c.close()
                self.assertEqual(inspect_demo(d)["samples"], 2)
                paths.append(d / "demo.npz")
                with np.load(paths[-1]) as data:
                    np.testing.assert_array_equal(pre, data["vec"][0])
                    obs = to_tensors(data, "cpu")
                    logits = old(obs)[0]
                    original = old(dict(obs, mask=obs["mask"][:, :LEGACY_COUNT]))[0]
                    torch.testing.assert_close(logits[:, :LEGACY_COUNT], original)
                    self.assertTrue(torch.equal(logits.argmax(1), original.argmax(1)))
                    legacy = dict(data, mask=data["mask"][:, :LEGACY_COUNT], labels=np.ones(2, np.int64))
                    np.savez(base / "old.npz", **legacy)
            data = load_demos(paths + [base / "old.npz"])
            self.assertFalse(data["mask"][-1, LEGACY_COUNT:].any())
            model = load_checkpoint(path, upgrade=True)[0]
            before = model.pi.weight.detach().clone()
            model, _ = train_bc(data, model=model, epochs=1, device="cpu")
            self.assertTrue(torch.isfinite(model.pi.weight.grad).all())
            self.assertFalse(torch.equal(before[LEGACY_COUNT:], model.pi.weight[LEGACY_COUNT:]))
            rows = [json.loads(line) for line in (d / "steps.jsonl").read_text().splitlines()]
            rows[0]["bc_row"] = 0
            (d / "steps.jsonl").write_text("\n".join(map(json.dumps, rows)))
            with self.assertRaises(ValueError):
                inspect_demo(d)

    @unittest.skipUnless(os.environ.get("DISPLAY"), "Tk needs a display or xvfb-run")
    def test_window(self):
        from concurrent.futures import ThreadPoolExecutor
        import tkinter as tk
        import time
        from scripts.collect_human import CaptureWindow
        root = tk.Tk()
        with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(1) as pool:
            c = Capture(tmp, "mock", "wood", 7202)
            w = CaptureWindow(root, c, pool)

            def wait(predicate):
                deadline = time.monotonic() + 10
                while not predicate():
                    root.update()
                    if w.error:
                        raise w.error
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(.005)
            try:
                wait(lambda: w.future is None)
                v = w.view
                v.focus_force()
                v.event_generate("<Motion>", x=229, y=200)
                self.assertIsNone(w.keys.next())
                v.event_generate("<KeyPress-Right>")
                v.event_generate("<KeyRelease-Right>")
                wait(lambda: c.steps and w.future is None)
                self.assertEqual(c.last["macro"], "fine_right")
                v.event_generate("<KeyPress-j>")
                wait(lambda: c.steps >= 3)
                v.event_generate("<KeyRelease-j>")
                wait(lambda: w.future is None)
                self.assertEqual(c.last["macro"], "turn_left")
                self.assertIsNone(w.keys.next())
                v.event_generate("<KeyPress-q>")
                v.event_generate("<KeyRelease-q>")
                wait(lambda: c.last["macro"] == "turn_left_big" and w.future is None)
                v.event_generate("<ButtonPress-1>", x=200, y=200)
                v.event_generate("<ButtonRelease-1>", x=200, y=200)
                wait(lambda: c.last["macro"] == "mine_hold" and w.future is None)
                start = c.steps
                v.event_generate("<KeyPress-d>")
                wait(lambda: c.steps >= start + 2)
                v.event_generate("<KeyRelease-d>")
                v.event_generate("<KeyPress-Escape>")
                wait(lambda: w.future is None)
                self.assertEqual(c.last["macro"], "strafe_right")
                self.assertFalse(w.locked or w.auto or w.keys.held)
            finally:
                w.finish()
                pool.submit(c.close).result()
                root.destroy()
