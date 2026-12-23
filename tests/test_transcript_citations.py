"""The transcript in the sidebar and the [Line X] numbers that point into it.

A citation is only worth something if line X is the same turn in the sidebar,
in the document store and in the model prompt. The tests number the turns
themselves, from 1, and compare all three places with that. They report line
numbers only, so a failure never prints transcript text.
"""

import json
import re
import shutil
from html.parser import HTMLParser
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
TRANSCRIPT = Path("doc/RAG/116_P8_conversation.json")


def write_transcript(app_dir, turns):
    path = app_dir / "doc" / "RAG" / "116_P8_conversation.json"
    path.write_text(json.dumps({"full_conversation": turns}), encoding="utf-8")


def visible_text(html):
    """The text a browser shows for a piece of HTML, with single spaces."""
    parts = []
    parser = HTMLParser()
    parser.handle_data = parts.append
    parser.feed(html)
    parser.close()
    return " ".join("".join(parts).split())


def sidebar_lines(at):
    """The visible transcript lines in the sidebar, in order."""
    texts = [visible_text(m.value) for m in at.sidebar.markdown]
    return [text for text in texts if re.match(r"\[Line \d+\]", text)]


def stored_lines():
    """The transcript lines in the document store, in id order."""
    import chromadb

    records = chromadb.PersistentClient(path="./rag_store").get_collection("therapy").get()
    turns = [
        (int(doc_id[len("ref_"):]), text)
        for doc_id, text in zip(records["ids"], records["documents"])
        if doc_id.startswith("ref_")
    ]
    return [text for _, text in sorted(turns)]


def prompt_for(at, fake_openai, question):
    """The system prompt the model gets for a question, asked in a fresh chat."""
    from utils.input_parser import MessageBuffer

    at.session_state["message_buffer"] = MessageBuffer()
    before = len(fake_openai.requests)
    at.chat_input[0].set_value(question).run()
    assert len(fake_openai.requests) == before + 1
    return fake_openai.requests[-1]["messages"][0]["content"].split("Session context:\n", 1)[1]


def differing_lines(actual, expected):
    """1-based numbers of the lines that differ, plus any line that is missing or extra."""
    longest = max(len(actual), len(expected))
    padded = [lines + [None] * (longest - len(lines)) for lines in (actual, expected)]
    return [n for n, (a, b) in enumerate(zip(*padded), start=1) if a != b]


def assert_numbers_agree(at, fake_openai, turns):
    expected = [f"[Line {n}] {turn}" for n, turn in enumerate(turns, start=1)]
    assert differing_lines(sidebar_lines(at), expected) == []
    assert differing_lines(stored_lines(), expected) == []
    not_in_prompt = [
        n
        for n, turn in enumerate(turns, start=1)
        if expected[n - 1] not in prompt_for(at, fake_openai, turn)
    ]
    assert not_in_prompt == []


def use_tracked_transcript(app_dir):
    shutil.copy(REPO_ROOT / TRANSCRIPT, app_dir / TRANSCRIPT)
    return json.loads((app_dir / TRANSCRIPT).read_text(encoding="utf-8"))["full_conversation"]


@pytest.mark.parametrize(
    "turn, shown",
    [
        ("Client: It fell <laughs> from 90 to <40 & stayed.", None),
        ("Therapist: Read <b>this</b> &amp; stop.", None),
        ("Observer: The recorder was paused.", None),
        ("(A door closes.)", None),
        ("Client:No space here. He said Client: hello.", "Client: No space here. He said Client: hello."),
    ],
)
def test_sidebar_shows_each_turn_as_written(make_app, app_dir, turn, shown):
    write_transcript(app_dir, ["Therapist: Hello.", turn])
    at = make_app().run()
    assert not at.exception
    assert sidebar_lines(at) == ["[Line 1] Therapist: Hello.", f"[Line 2] {shown or turn}"]


def test_line_numbers_agree_for_every_turn(make_app, fake_openai, fake_turns):
    at = make_app().run()
    assert_numbers_agree(at, fake_openai, fake_turns)


def test_line_numbers_agree_after_the_store_is_rebuilt(make_app, fake_openai, app_dir, fake_turns):
    make_app().run()
    shutil.rmtree(app_dir / "rag_store")
    at = make_app().run()
    assert_numbers_agree(at, fake_openai, fake_turns)


def test_line_numbers_agree_for_the_tracked_transcript(make_app, fake_openai, app_dir):
    turns = use_tracked_transcript(app_dir)
    at = make_app().run()
    assert_numbers_agree(at, fake_openai, turns)


def test_committed_store_holds_the_tracked_transcript(make_app, app_dir):
    """A deployment starts from the committed store, not from an empty one."""
    turns = use_tracked_transcript(app_dir)
    shutil.copytree(REPO_ROOT / "rag_store", app_dir / "rag_store")
    at = make_app().run()
    assert not at.exception
    assert differing_lines(stored_lines(), sidebar_lines(at)) == []
    assert len(stored_lines()) == len(turns)
