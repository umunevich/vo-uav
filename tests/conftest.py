import sys
from pathlib import Path

# Make ``src`` importable when running ``pytest`` from the vo-uav directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
