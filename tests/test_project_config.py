"""Checks that setup files and the README point at things that exist and work."""

import json
import re
from pathlib import Path

import toml

REPO_ROOT = Path(__file__).resolve().parent.parent
README = (REPO_ROOT / "README.md").read_text(encoding="utf-8")


# ---------- Dev container ----------
def test_devcontainer_opens_and_starts_existing_files():
    text = (REPO_ROOT / ".devcontainer" / "devcontainer.json").read_text(encoding="utf-8")
    config = json.loads(re.sub(r"^\s*//.*$", "", text, flags=re.M))
    opened = config["customizations"]["codespaces"]["openFiles"]
    [started] = re.findall(r"streamlit run (\S+)", config["postAttachCommand"]["server"])
    missing = [name for name in [*opened, started] if not (REPO_ROOT / name).is_file()]
    assert missing == []


# ---------- README ----------
def test_readme_secrets_example_enables_the_app(make_app):
    """With the README's secrets.toml, the app opens and its first listed user can log in."""
    [example] = re.findall(r"```toml\n(.*?)```", README, flags=re.S)
    secrets = toml.loads(example)
    at = make_app(secrets=secrets, logged_in=False).run()
    assert [e.value for e in at.error] == []
    user = secrets["credentials"]["users"][0]
    at.text_input[0].set_value(user["username"])
    at.text_input[1].set_value(user["password"])
    at.button[0].click().run()
    assert not at.exception
    assert not at.error
    assert at.title[0].value == "TeamMait"


def test_readme_project_structure_exists():
    [tree] = re.findall(r"## Project Structure\s+```\n.*?\n(.*?)```", README, flags=re.S)
    parents, missing = [], []
    for line in tree.splitlines():
        indent, name = re.match(r"([│ ]*)[├└]── (\S+)", line).groups()
        depth = len(indent) // 4
        parents[depth:] = [name]
        path = "/".join(part.rstrip("/") for part in parents)
        if not (REPO_ROOT / path).exists():
            missing.append(path)
    assert missing == []
