"""Offline checks. No game, optimizer, formal seeds or deployed weights needed."""

import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from mc_rl.agents import PolicyAgent
from mc_rl.features import vector_size
from mc_rl.macros import NUM_MACROS
from mc_rl.models import ActorCritic, save_checkpoint
from scripts import mcrl
from survive_day.eval import agent_pov_size


class RouteResolutionTest(unittest.TestCase):
    def test_cli_defaults_and_explicit_legacy(self):
        for name in ["demo", "bc", "dagger", "ppo", "eval"]:
            options = [name, "--run", "unused"]
            if name == "bc":
                options.extend(["--demos", "unused.npz"])
            with self.subTest(name=name), patch.object(mcrl, "cmd_" + name) as dispatch:
                mcrl.main(options)
                self.assertEqual(dispatch.call_args.args[0].pov_size, None if name == "eval" else 128)
                mcrl.main(options + ["--pov-size", "64"])
                self.assertEqual(dispatch.call_args.args[0].pov_size, 64)

    def test_reject_wrong_demos_before_game_or_training(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(mcrl, "_display_env") as display:
            path = Path(directory) / "samples.npz"
            for size, count in [(64, 33), (128, 48), (128, 33)]:
                np.savez_compressed(path, pov=np.zeros((2, size, size, 3), np.uint8),
                                    mask=np.ones((2, count), bool))
                if count == 33:
                    mcrl._check_demos([path], size)
                if size == 128 and count == 33:
                    continue
                for name in ["bc", "dagger"]:
                    with self.assertRaisesRegex(ValueError, "samples.npz"):
                        mcrl.main([name, "--run", directory, "--demos", str(path), "--device", "cpu"])
            display.assert_not_called()

    def test_submission_reads_checkpoint_size_and_cli_checks_init(self):
        self.assertEqual(NUM_MACROS, 33)
        with tempfile.TemporaryDirectory() as directory, patch.object(mcrl, "_display_env") as display:
            folder = Path(directory)
            (folder / "weights").mkdir()
            policy = folder / "weights" / "policy.pt"
            submit = folder / "submission.py"
            submit.write_bytes((Path(mcrl.ROOT) / "submission.py").read_bytes())
            for size in [64, 128]:
                model = ActorCritic(vector_size(), NUM_MACROS, pov_size=size)
                save_checkpoint(str(policy), model)
                agent = runpy.run_path(str(submit))["agent"]
                self.assertEqual(agent_pov_size(agent), (size, size))
                self.assertTrue(agent.deterministic)
                self.assertEqual(PolicyAgent(model).pov_size, size)
                other = 192 - size
                with self.assertRaisesRegex(ValueError, "POV"):
                    PolicyAgent(model, pov_size=other)
                for name in ["dagger", "ppo"]:
                    with self.assertRaisesRegex(ValueError, "Checkpoint expects"):
                        mcrl.main([name, "--run", directory, "--device", "cpu", "--init", str(policy),
                                   "--pov-size", str(other)])
            display.assert_not_called()
