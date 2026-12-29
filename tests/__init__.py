"""Set up the same flat module search path as the experiment runner."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), *(str(d) for d in sorted((ROOT / "src").iterdir()) if d.is_dir())]
