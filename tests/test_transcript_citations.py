"""The transcript in the sidebar and the [Line X] numbers that point into it."""

import json
import re
from html.parser import HTMLParser

import pytest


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
