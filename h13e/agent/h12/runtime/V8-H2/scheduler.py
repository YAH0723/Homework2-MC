"""Application entry point for V8-H2 when loaded next to the frozen V8-H1."""
from pathlib import Path
import sys
root=Path(__file__).resolve().parent
sys.path[:0]=[str(root),str(root.parent/'V8-H1'/'planner')]
from runtime_h2 import Scheduler
__all__=['Scheduler']
