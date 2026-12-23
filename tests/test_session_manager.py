"""Tests for the session files written by ``utils/session_manager.py``."""

import json

import pytest

from utils.session_manager import SessionManager

FIRST = {"messages": [{"role": "user", "content": "The lantern is humming."}]}
SECOND = {"messages": [{"role": "user", "content": "The stairs are wet. " * 50}]}


@pytest.fixture
def store(tmp_path, monkeypatch):
    """Storage folder that does not exist yet, as on a first run."""
    folder = tmp_path / "user_sessions"
    monkeypatch.setattr(SessionManager, "STORAGE_DIR", folder)
    return folder


def files_in(folder):
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())


class DuringSave(dict):
    """Runs ``action`` when json reads it, which is after the save opened its file."""

    def __init__(self, data, action):
        super().__init__(data)
        self.action = action

    def items(self):
        self.action()
        return super().items()


# ---------- Saving ----------
def test_failed_save_keeps_the_saved_conversation(store):
    SessionManager.save_conversations("ada", "s1", FIRST)

    unwritable = {"messages": [{"role": "user", "content": object()}]}
    assert SessionManager.save_conversations("ada", "s1", unwritable) is False

    assert SessionManager.load_conversations("ada", "s1") == FIRST
    assert files_in(store) == ["ada/s1_conversations.json"]


def test_failed_save_keeps_the_saved_metadata(store):
    metadata = SessionManager.create_session("ada", "s1")

    assert SessionManager.save_session_metadata("ada", "s1", {**metadata, "x": object()}) is False

    assert SessionManager.load_session_metadata("ada", "s1") == metadata


def test_interrupted_save_keeps_the_saved_conversation(store):
    SessionManager.save_conversations("ada", "s1", FIRST)

    def interrupt():
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        SessionManager.save_conversations("ada", "s1", DuringSave(SECOND, interrupt))

    assert SessionManager.load_conversations("ada", "s1") == FIRST


def test_reader_sees_the_old_conversation_until_the_save_is_complete(store):
    SessionManager.save_conversations("ada", "s1", FIRST)
    seen = []

    def read():
        seen.append(SessionManager.load_conversations("ada", "s1"))

    assert SessionManager.save_conversations("ada", "s1", DuringSave(SECOND, read))

    assert seen == [FIRST]
    assert SessionManager.load_conversations("ada", "s1") == SECOND


def test_overlapping_saves_leave_one_whole_conversation(store):
    def save_longer_one():
        assert SessionManager.save_conversations("ada", "s1", SECOND)

    assert SessionManager.save_conversations("ada", "s1", DuringSave(FIRST, save_longer_one))

    saved = (store / "ada" / "s1_conversations.json").read_text()
    assert json.loads(saved) == FIRST
    assert files_in(store) == ["ada/s1_conversations.json"]


def test_save_returns_false_when_the_storage_folder_cannot_be_made(store):
    store.write_text("a file is in the way")

    assert SessionManager.save_conversations("ada", "s1", FIRST) is False
    assert SessionManager.save_session_metadata("ada", "s1", {"status": "active"}) is False


def test_text_in_any_language_survives_and_is_stored_as_ascii(store):
    # ASCII on disk reads the same whatever the computer's default encoding is.
    conversation = {"messages": [{"role": "user", "content": "Zoë: 灯塔 🙂 \ud83d"}]}

    assert SessionManager.save_conversations("ada", "s1", conversation)

    assert SessionManager.load_conversations("ada", "s1") == conversation
    assert (store / "ada" / "s1_conversations.json").read_bytes().isascii()
