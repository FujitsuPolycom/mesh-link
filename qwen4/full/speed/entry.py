"""Select the replay implementation while reusing the original diagnostic protocol."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import worker
from replay import ReplayStage

if __name__ == "__main__":
    worker.Stage = ReplayStage
    worker.main()
