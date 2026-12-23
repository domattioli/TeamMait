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


# ---------- Creating ----------
def test_new_session_starts_active_and_empty(store):
    metadata = SessionManager.create_session("ada", "s1")

    assert SessionManager.session_exists("ada", "s1")
    assert SessionManager.load_session_metadata("ada", "s1") == metadata
    assert SessionManager.load_conversations("ada", "s1") == {"messages": []}


def test_creating_an_existing_session_is_refused_and_changes_nothing(store):
    metadata = SessionManager.create_session("ada", "s1")
    SessionManager.save_conversations("ada", "s1", FIRST)

    with pytest.raises(FileExistsError):
        SessionManager.create_session("ada", "s1")

    assert SessionManager.load_conversations("ada", "s1") == FIRST
    assert SessionManager.load_session_metadata("ada", "s1") == metadata


@pytest.mark.parametrize("lost_file", ["metadata", "conversations"])
def test_creating_over_a_half_lost_session_is_refused_and_changes_nothing(store, lost_file):
    SessionManager.create_session("ada", "s1")
    SessionManager.save_conversations("ada", "s1", FIRST)
    (store / "ada" / f"s1_{lost_file}.json").unlink()
    before = {name: (store / name).read_bytes() for name in files_in(store)}

    with pytest.raises(FileExistsError):
        SessionManager.create_session("ada", "s1")

    assert {name: (store / name).read_bytes() for name in files_in(store)} == before


def test_failed_create_can_be_tried_again(store, monkeypatch):
    real_dump = json.dump

    def disk_full_on_metadata(data, f, **kwargs):
        if "session_id" in data:
            raise OSError("No space left on device")
        real_dump(data, f, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(json, "dump", disk_full_on_metadata)
        with pytest.raises(OSError, match="No space left"):
            SessionManager.create_session("ada", "s1")

    assert files_in(store) == []
    SessionManager.create_session("ada", "s1")
    assert SessionManager.session_exists("ada", "s1")
