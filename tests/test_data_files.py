"""Checks on the tracked transcripts, prompts, supporting documents and logs.

These tests read the tracked files but never contain or print their text:
failures name a file and line numbers only.
"""

import json
import re
import shutil
import sqlite3
import zipfile
from contextlib import closing
from itertools import zip_longest
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
RAG = ROOT / "doc" / "RAG"
SUPPORTING = RAG / "supporting_documents"
TRANSCRIPTS = sorted(RAG.glob("*_conversation.json"))
SCRUB_MARKER = b"***REMOVED***"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_name(path):
    return path.name


def shown_transcript():
    """Path of the transcript the app shows, from SESSION_ID in Home.py."""
    source = (ROOT / "Home.py").read_text(encoding="utf-8")
    [session] = re.findall(r'^SESSION_ID = "([^"]+)"$', source, flags=re.MULTILINE)
    return RAG / f"{session}_conversation.json"


def test_transcript_shown_by_the_app_is_tracked():
    assert shown_transcript() in TRANSCRIPTS


@pytest.mark.parametrize("path", TRANSCRIPTS, ids=file_name)
def test_every_turn_has_a_known_speaker_and_text(path):
    # The sidebar shows a turn that names neither speaker without a speaker label.
    turns = read_json(path)["full_conversation"]
    bad_lines = [
        n for n, turn in enumerate(turns, 1) if not re.match(r"(Therapist|Client): \S", turn)
    ]
    assert turns
    assert bad_lines == []


@pytest.mark.parametrize("path", TRANSCRIPTS, ids=file_name)
def test_three_turn_sequences_repeat_the_conversation(path):
    data = read_json(path)
    turns = data["full_conversation"]
    expected = [turns[i : i + 3] for i in range(len(turns) - 2)]
    pairs = zip_longest(data.get("three_turn_sequences", expected), expected)
    bad_sequences = [n for n, (found, wanted) in enumerate(pairs, 1) if found != wanted]
    assert bad_sequences == []


def test_prompt_quotes_appear_at_their_cited_lines():
    turns = read_json(RAG / "281_P10_conversation.json")["full_conversation"]
    items = read_json(ROOT / "doc" / "interaction_prompts" / "interaction_prompts.json")
    checked, wrong = 0, []
    for item in items["feedback_items"]:
        for evidence in item["evidence"]:
            lines = evidence["lines"] if "lines" in evidence else [evidence["line"]]
            quotes = re.findall(r'"([^"]+)"', evidence["text"])
            for quote, line in zip_longest(quotes, lines):
                checked += 1
                # A comma or full stop before the closing quote may belong to the sentence around it.
                found = (
                    quote
                    and line
                    and 1 <= line <= len(turns)
                    and re.search(rf"(?<!\w){re.escape(quote.rstrip(',.'))}(?!\w)", turns[line - 1])
                )
                if not found:
                    wrong.append((item["id"], line))
    assert checked
    assert wrong == []


def test_committed_vector_store_matches_the_displayed_transcript(tmp_path):
    # The app repairs an outdated store on its first page load. A committed store that is
    # already right keeps line numbers correct even if that update fails.
    turns = read_json(shown_transcript())["full_conversation"]
    expected = {f"ref_{i}": f"[Line {i + 1}] {turn}" for i, turn in enumerate(turns)}
    copy = shutil.copy(ROOT / "rag_store" / "chroma.sqlite3", tmp_path)
    with closing(sqlite3.connect(copy)) as db:
        stored = dict(
            db.execute(
                "SELECT e.embedding_id, m.string_value FROM embeddings e"
                " JOIN embedding_metadata m ON m.id = e.id"
                " WHERE m.key = 'chroma:document' AND e.embedding_id LIKE 'ref!_%' ESCAPE '!'"
            )
        )
    stale = sorted(k for k in {*stored, *expected} if stored.get(k) != expected.get(k))
    assert stale == []


def test_supporting_documents_can_be_read():
    # The app leaves out a supporting document it cannot read and only writes a log line.
    from docx import Document

    unreadable = []
    for path in [*SUPPORTING.glob("*.json"), *SUPPORTING.glob("*.docx")]:
        try:
            if path.suffix == ".json":
                ok = isinstance(read_json(path), dict)
            else:
                ok = any(p.text.strip() for p in Document(str(path)).paragraphs)
        except Exception:
            ok = False
        if not ok:
            unreadable.append(path.name)
    assert unreadable == []


def test_analytics_log_holds_whole_records_of_the_test_login_only():
    # The repository is public: sessions of real participants must never be committed.
    text = (ROOT / "logs" / "session_analytics.jsonl").read_text(encoding="utf-8")
    bad_lines = []
    for n, line in enumerate(text.splitlines(), 1):
        try:
            record = json.loads(line)
            ok = record["username"] == "test" and record["session_id"] and record["event_type"]
        except (ValueError, KeyError, TypeError):
            ok = False
        if not ok:
            bad_lines.append(n)
    assert text
    assert bad_lines == []


def test_no_secret_scrub_marker_is_left_inside_tracked_text():
    # A history scrub once replaced part of ordinary words with this marker.
    paths = [ROOT / name for name in (".gitignore", "README.md", "Home.py", "requirements.txt")]
    for folder in ("doc", "logs", "utils"):
        paths += [p for p in (ROOT / folder).rglob("*") if p.is_file()]
    damaged = []
    for path in paths:
        if path.suffix == ".docx":
            with zipfile.ZipFile(path) as archive:
                content = b"".join(archive.read(name) for name in archive.namelist())
        else:
            content = path.read_bytes()
        if SCRUB_MARKER in content:
            damaged.append(str(path.relative_to(ROOT)))
    assert damaged == []
