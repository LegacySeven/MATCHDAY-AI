"""Run Matchday AI commands with the active Python environment."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ACTIONS = {
    "test": ["-m", "unittest", "discover", "-s", "tests", "-v"],
    "train": ["main.py"],
    "predict": ["predict.py"],
    "dashboard": ["-m", "streamlit", "run", "dashboard.py", "--browser.gatherUsageStats", "false"],
    "refresh": ["-m", "src.data_ingestion", "--refresh-recent"],
    "live": ["live_predictions.py"],
}


def invoke(args):
    return subprocess.run([sys.executable, "-X", "utf8", *args], cwd=ROOT).returncode


def main(argv):
    action = argv[0].lower() if argv else "help"
    if action == "help":
        print("python run.py Setup | Test | Train | Predict | Dashboard | Refresh | Live")
        return 0
    if action == "setup":
        result = invoke([
            "-m", "pip", "install", "--disable-pip-version-check", "--cache-dir",
            "data/processed/pip-cache", "-r", "requirements.txt",
        ])
        return result or invoke(["-m", "pip", "check"])
    command = ACTIONS.get(action)
    if command is None:
        print(f"Unknown action {action}. Run python run.py Help.", file=sys.stderr)
        return 2
    return invoke(command + argv[1:])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
