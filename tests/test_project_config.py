"""Checks that setup files and the README point at things that exist and work."""

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------- Dev container ----------
def test_devcontainer_opens_and_starts_existing_files():
    text = (REPO_ROOT / ".devcontainer" / "devcontainer.json").read_text(encoding="utf-8")
    config = json.loads(re.sub(r"^\s*//.*$", "", text, flags=re.M))
    opened = config["customizations"]["codespaces"]["openFiles"]
    [started] = re.findall(r"streamlit run (\S+)", config["postAttachCommand"]["server"])
    missing = [name for name in [*opened, started] if not (REPO_ROOT / name).is_file()]
    assert missing == []
