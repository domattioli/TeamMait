"""The system message sent to the model: its rules agree, and its citations match the screen."""

import re

import pytest

RETRIEVED_LINE = re.compile(r"\[Line (\d+)\] ")


@pytest.fixture
def asked_app(make_app):
    at = make_app().run()
    at.chat_input[0].set_value("How did the therapist handle the lantern?").run()
    assert not at.exception
    return at


@pytest.fixture
def system_message(asked_app, fake_openai):
    message = fake_openai.requests[0]["messages"][0]
    assert message["role"] == "system"
    return message["content"]


def test_no_rule_orders_the_closing_question_another_rule_forbids(system_message):
    rules = [line for line in system_message.splitlines() if line.startswith("- ")]
    forbidding = [r for r in rules if re.search(r"\bnever end messages with offers\b", r, re.I)]
    ordering = [
        r
        for r in rules
        if re.search(r"\bask\b.*\b(whether|if)\b", r) and not re.search(r"\b(not|never)\b", r, re.I)
    ]
    assert not (forbidding and ordering), ordering


def test_citation_format_matches_context_and_sidebar(asked_app, system_message, fake_turns):
    assert "[Line X]" in system_message
    cited = [int(n) for n in RETRIEVED_LINE.findall(system_message)]
    assert cited
    sidebar = [m.value for m in asked_app.sidebar.markdown]
    for n in cited:
        speaker, words = fake_turns[n - 1].split(": ", 1)
        assert f"[Line {n}] {speaker}: {words}" in system_message
        assert any(f"[Line {n}] {speaker}:" in shown and words in shown for shown in sidebar)


def test_context_follows_the_rules_and_rules_do_not_run_together(system_message):
    rules = system_message[: RETRIEVED_LINE.search(system_message).start()]
    assert "[Line X]" in rules
    assert "SCOPE RESTRICTIONS" in rules
    # A forgotten newline or space where two string pieces join, such as "rule.- Next" or "one.Two".
    assert re.findall(r".{0,20}(?:[.!?:)][A-Z]|\S- [A-Z]).{0,20}", rules) == []
