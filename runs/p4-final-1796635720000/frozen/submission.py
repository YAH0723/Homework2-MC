"""Load the route 3 policy for the official evaluation interface."""

from pathlib import Path

from mc_rl.agents import PolicyAgent
from mc_rl.models import load_checkpoint


checkpoint = Path(__file__).resolve().parent / "weights" / "policy.pt"
model, _ = load_checkpoint(checkpoint, device="cpu")
agent = PolicyAgent(model, device="cpu", deterministic=True, pov_size=model.pov_size)
