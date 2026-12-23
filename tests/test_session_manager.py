"""Tests for the session files written by ``utils/session_manager.py``."""

import errno
import json
import os
import stat
from datetime import datetime, timedelta

import pytest

from utils import session_manager
from utils.session_manager import SessionManager

FIRST = {"messages": [{"role": "user", "content": "The lantern is humming."}]}
SECOND = {"messages": [{"role": "user", "content": "The stairs are wet. " * 50}]}


@pytest.fixture
def store(tmp_path, monkeypatch):
    """Storage folder that does not exist yet, as on a first run."""
    folder = tmp_path / "srv" / "app" / "user_sessions"
    folder.parent.mkdir(parents=True)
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


@pytest.mark.skipif(os.name != "posix", reason="Windows has no such file permissions")
@pytest.mark.parametrize("mode", [0o600, 0o660])
def test_save_keeps_the_file_permissions_at_every_moment(store, mode):
    SessionManager.create_session("ada", "s1")
    path = store / "ada" / "s1_conversations.json"
    path.chmod(mode)
    while_saving = []

    def look():
        while_saving.extend(stat.S_IMODE(p.stat().st_mode) for p in path.parent.glob(".*.tmp"))

    old_umask = os.umask(0o022)
    try:
        assert SessionManager.save_conversations("ada", "s1", DuringSave(FIRST, look))
    finally:
        os.umask(old_umask)

    assert while_saving == [mode]
    assert stat.S_IMODE(path.stat().st_mode) == mode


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


def test_messages_in_a_tuple_are_saved_as_a_list(store):
    assert SessionManager.save_conversations("ada", "s1", {"messages": tuple(FIRST["messages"])})

    assert SessionManager.load_conversations("ada", "s1") == FIRST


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


# ---------- Names ----------
CALLS = {
    "create_session": (),
    "load_session_metadata": (),
    "save_session_metadata": ({"status": "active"},),
    "load_conversations": (),
    "save_conversations": (SECOND,),
    "update_session_activity": (),
    "session_exists": (),
}


@pytest.mark.parametrize(
    "username, session_id",
    [
        ("../outside", "s1"),
        ("../../x", "s1"),
        ("..", "s1"),
        ("ada/../bob", "s1"),
        ("./bob", "s1"),
        ("bob/", "s1"),
        ("", "s1"),
        (".", "s1"),
        ("ada", "../bob/s1"),
        ("ada", "../../s1"),
    ],
)
def test_name_that_reaches_another_folder_is_refused(store, tmp_path, username, session_id):
    SessionManager.create_session("ada", "own")
    SessionManager.create_session("bob", "s1")
    SessionManager.save_conversations("bob", "s1", FIRST)
    before = sorted(tmp_path.rglob("*"))

    for method, extra in CALLS.items():
        with pytest.raises(ValueError, match="username or session id"):
            getattr(SessionManager, method)(username, session_id, *extra)
            pytest.fail(f"{method} accepted the name")

    assert sorted(tmp_path.rglob("*")) == before
    assert SessionManager.load_conversations("bob", "s1") == FIRST


def test_absolute_names_are_refused(store, tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()

    with pytest.raises(ValueError, match="username or session id"):
        SessionManager.save_conversations(str(elsewhere), "s1", FIRST)
    with pytest.raises(ValueError, match="username or session id"):
        SessionManager.save_conversations("ada", str(elsewhere / "s1"), FIRST)

    assert list(elsewhere.iterdir()) == []


@pytest.mark.parametrize(
    "username",
    ["ada lovelace", "ada.lovelace", ".ada", "ada..l", "ada@example.org", "Zoë 灯塔", "clinic/ada"],
)
def test_ordinary_username_keeps_its_folder(store, username):
    # Earlier versions stored a session exactly here, so it must still be found.
    folder = store / username
    folder.mkdir(parents=True)
    (folder / "s1_conversations.json").write_text(json.dumps(FIRST))

    assert SessionManager.load_conversations(username, "s1") == FIRST
    assert SessionManager.save_conversations(username, "s1", SECOND)
    SessionManager.create_session(username, "session 2.b")

    assert files_in(folder) == [
        "s1_conversations.json",
        "session 2.b_conversations.json",
        "session 2.b_metadata.json",
    ]


def test_looking_for_a_session_creates_no_folder(store):
    assert SessionManager.load_session_metadata("ada", "s1") is None
    assert SessionManager.load_conversations("ada", "s1") == {"messages": []}
    assert SessionManager.update_session_activity("ada", "s1") is False
    assert SessionManager.session_exists("ada", "s1") is False

    assert not store.exists()


# ---------- Damaged or odd files ----------
@pytest.mark.parametrize(
    "damaged",
    [
        b'{"messages": [{"role": "user", "content": "The lant',
        b"",
        b'{"messages": [{"role": "user", "content": "\xff\xfe"}]}',
        b'[{"role": "user", "content": "The lantern is humming."}]',
        b"null",
        b'{"messages": null, "note": "kept"}',
        b"[" * 200_000,
    ],
    ids=["cut-off", "empty", "not-utf-8", "list", "null", "messages-null", "too-deep"],
)
def test_damaged_conversation_is_kept_when_the_next_save_replaces_it(store, damaged):
    SessionManager.create_session("ada", "s1")
    (store / "ada" / "s1_conversations.json").write_bytes(damaged)

    assert SessionManager.load_conversations("ada", "s1") == {"messages": []}
    assert SessionManager.save_conversations("ada", "s1", FIRST)

    assert SessionManager.load_conversations("ada", "s1") == FIRST
    assert damaged in [(store / name).read_bytes() for name in files_in(store)]


def test_every_damaged_conversation_is_kept(store):
    SessionManager.create_session("ada", "s1")
    for damaged in ("{ first", "{ second"):
        (store / "ada" / "s1_conversations.json").write_text(damaged)
        assert SessionManager.load_conversations("ada", "s1") == {"messages": []}

    kept = [p.read_text() for p in (store / "ada").glob("s1_conversations.json.*")]
    assert sorted(kept) == ["{ first", "{ second"]


@pytest.mark.parametrize(
    "error",
    [
        OSError(errno.EIO, "Input/output error"),
        OSError(errno.EMFILE, "Too many open files"),
        PermissionError(errno.EACCES, "Permission denied"),
        MemoryError(),
    ],
    ids=["disk-error", "too-many-files", "permission", "memory"],
)
def test_healthy_conversation_survives_a_passing_read_error(store, monkeypatch, error):
    SessionManager.save_conversations("ada", "s1", FIRST)

    def failing_open(*args, **kwargs):
        raise error

    with monkeypatch.context() as patch:
        patch.setattr(session_manager, "open", failing_open, raising=False)
        with pytest.raises(type(error)):
            SessionManager.load_conversations("ada", "s1")

    assert files_in(store) == ["ada/s1_conversations.json"]
    assert SessionManager.load_conversations("ada", "s1") == FIRST


def test_damaged_conversation_that_cannot_be_renamed_is_an_error(store, monkeypatch):
    # An empty result here would let the next save replace the only copy.
    SessionManager.create_session("ada", "s1")
    path = store / "ada" / "s1_conversations.json"
    path.write_text("{")

    def failing_replace(*args):
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(os, "replace", failing_replace)
    with pytest.raises(OSError, match="Input/output error"):
        SessionManager.load_conversations("ada", "s1")

    assert path.read_text() == "{"


def test_damaged_conversation_already_renamed_by_another_load_counts_as_empty(store, monkeypatch):
    SessionManager.create_session("ada", "s1")
    path = store / "ada" / "s1_conversations.json"
    path.write_text("{")
    real_replace = os.replace

    def second_to_rename(source, target):
        real_replace(source, store / "renamed by the other load")
        real_replace(source, target)

    monkeypatch.setattr(os, "replace", second_to_rename)
    assert SessionManager.load_conversations("ada", "s1") == {"messages": []}


def test_conversation_without_messages_loads_with_an_empty_list(store):
    SessionManager.create_session("ada", "s1")
    (store / "ada" / "s1_conversations.json").write_text('{"note": "kept"}')

    assert SessionManager.load_conversations("ada", "s1") == {"note": "kept", "messages": []}


@pytest.mark.parametrize("not_a_conversation", [[{"role": "user"}], None, {"messages": None}])
def test_save_refuses_what_load_could_not_return(store, not_a_conversation):
    SessionManager.save_conversations("ada", "s1", FIRST)

    assert SessionManager.save_conversations("ada", "s1", not_a_conversation) is False

    assert SessionManager.load_conversations("ada", "s1") == FIRST


@pytest.mark.parametrize(
    "stored",
    [
        "",
        "[]",
        "null",
        '{"status": "active"}',
        '{"status": "active", "last_activity": "yesterday"}',
        '{"status": "active", "last_activity": 5}',
        '{"status": "active", "last_activity": "2999-01-01T00:00:00+00:00"}',
    ],
    ids=["empty", "list", "null", "no-timestamp", "bad-timestamp", "number", "with-timezone"],
)
def test_damaged_metadata_means_no_session_and_is_left_alone(store, stored):
    SessionManager.create_session("ada", "s1")
    path = store / "ada" / "s1_metadata.json"
    path.write_text(stored)

    assert SessionManager.load_session_metadata("ada", "s1") is None
    assert SessionManager.session_exists("ada", "s1") is False
    assert SessionManager.update_session_activity("ada", "s1") is False

    assert path.read_text() == stored


# ---------- Timeout ----------
@pytest.fixture
def clock(monkeypatch):
    """Clock that stands still until a test moves ``clock.time``."""

    class Clock(datetime):
        time = datetime(2025, 3, 1, 12, 0)

        @classmethod
        def now(cls, tz=None):
            return cls.time

    monkeypatch.setattr(session_manager, "datetime", Clock)
    return Clock


@pytest.mark.parametrize(
    "passed, still_valid",
    [
        (timedelta(hours=24), True),
        (timedelta(hours=24, microseconds=1), False),
        (timedelta(hours=-1), True),  # The computer's clock was moved back.
    ],
)
def test_session_lasts_24_hours_after_its_last_activity(store, clock, passed, still_valid):
    SessionManager.create_session("ada", "s1")
    clock.time += passed

    assert SessionManager.session_exists("ada", "s1") is still_valid


def test_activity_starts_the_24_hours_again(store, clock):
    SessionManager.create_session("ada", "s1")

    clock.time += timedelta(hours=20)
    assert SessionManager.update_session_activity("ada", "s1") is True
    clock.time += timedelta(hours=20)

    assert SessionManager.session_exists("ada", "s1")


def test_timed_out_session_is_marked_once_and_stays_over(store, clock):
    SessionManager.create_session("ada", "s1")
    SessionManager.save_conversations("ada", "s1", FIRST)
    clock.time += timedelta(hours=25)
    path = store / "ada" / "s1_metadata.json"

    assert SessionManager.load_session_metadata("ada", "s1") is None
    assert json.loads(path.read_text())["status"] == "timeout"

    file_id = path.stat().st_ino, path.stat().st_mtime_ns
    assert SessionManager.update_session_activity("ada", "s1") is False
    assert SessionManager.session_exists("ada", "s1") is False
    assert (path.stat().st_ino, path.stat().st_mtime_ns) == file_id
    assert SessionManager.load_conversations("ada", "s1") == FIRST

    with pytest.raises(FileExistsError):
        SessionManager.create_session("ada", "s1")


def test_timeout_is_saved_where_an_open_file_cannot_be_replaced(store, clock, monkeypatch):
    # Windows refuses to replace a file that is still open. This imitates it.
    SessionManager.create_session("ada", "s1")
    clock.time += timedelta(hours=25)
    path = store / "ada" / "s1_metadata.json"
    opened = []
    real_replace = os.replace

    def recording_open(*args, **kwargs):
        opened.append(open(*args, **kwargs))
        return opened[-1]

    def windows_replace(source, target):
        if any(not f.closed and str(f.name) == str(target) for f in opened):
            raise PermissionError(errno.EACCES, "Access is denied")
        real_replace(source, target)

    monkeypatch.setattr(session_manager, "open", recording_open, raising=False)
    monkeypatch.setattr(os, "replace", windows_replace)
    assert SessionManager.load_session_metadata("ada", "s1") is None

    assert len(opened) == 2
    assert json.loads(path.read_text())["status"] == "timeout"


def test_completed_session_is_still_recorded_as_completed_a_day_later(store, clock):
    metadata = SessionManager.create_session("ada", "s1")
    SessionManager.save_session_metadata("ada", "s1", {**metadata, "status": "completed"})

    assert SessionManager.session_exists("ada", "s1") is False
    assert SessionManager.update_session_activity("ada", "s1") is False
    clock.time += timedelta(hours=25)
    assert SessionManager.load_session_metadata("ada", "s1") is None

    stored = json.loads((store / "ada" / "s1_metadata.json").read_text())
    assert stored["status"] == "completed"
