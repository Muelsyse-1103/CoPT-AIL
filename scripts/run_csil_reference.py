"""Entrypoint for isolated reference experiments; never changes legacy defaults."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from csil_reference.suite import parser, run

if __name__ == '__main__':
    run(parser().parse_args())
