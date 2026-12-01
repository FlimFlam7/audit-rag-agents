"""Run one audit case through run_audit.py.

evalkit quotes the {input_file} path with shlex, which on Windows adds single
quotes that cmd.exe passes through literally. This strips them and forwards
the path. Exit code and stdout pass straight through to evalkit.
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN_AUDIT = HERE.parent / "run_audit.py"

notes_path = sys.argv[1].strip("'\"")
sys.exit(subprocess.call([sys.executable, str(RUN_AUDIT), "audit", notes_path]))
