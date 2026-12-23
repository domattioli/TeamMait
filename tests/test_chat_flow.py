"""Chat behaviour of Home.py: what is saved, what is sent, what can be asked again."""

import pytest
from streamlit.runtime.scriptrunner_utils.script_requests import RerunData
from streamlit.runtime.scriptrunner_utils.script_run_context import get_script_run_ctx

ANSWER = "It appears the therapist checked distress [Line 3]."
QUESTION = "What did the therapist ask about the lantern?"
OTHER_QUESTION = "How did the session begin?"


def ask(at, question):
    at.chat_input[0].set_value(question).run()
    assert not at.exception
    return at


def turns(at):
    """Saved chat without the welcome message, as (role, content) pairs."""
    return [(m["role"], m["content"]) for m in at.session_state["messages"][1:]]


def sent(request):
    """Turns of one model request, without the system prompt and the welcome message."""
    return [(m["role"], m["content"]) for m in request["messages"][2:]]


def on_screen(at):
    return [md.value for m in at.chat_message for md in m.markdown]


def breaks_off():
    yield "The therapist first "
    raise RuntimeError("connection dropped")


def user_acts_while_streaming():
    yield "The therapist first "
    get_script_run_ctx().script_requests.request_rerun(RerunData())
    yield "asked about "
    yield "the lantern."


def user_presses_stop_while_streaming():
    yield "The therapist first "
    get_script_run_ctx().script_requests.request_stop()
    yield "asked about "
    yield "the lantern."


FAILURES = {
    "request fails": lambda: RuntimeError("boom"),
    "stream breaks off": breaks_off,
    "stream is empty": lambda: [],
    "stream is blank": lambda: [" ", "\n"],
}

INTERRUPTIONS = {
    "user acts": user_acts_while_streaming,
    "user presses stop": user_presses_stop_while_streaming,
}


def test_missing_api_key_is_reported_and_no_answer_is_saved(make_app, fake_openai):
    at = make_app(secrets={"SECRETS_ROTATED": True}).run()
    ask(at, QUESTION)
    assert "Missing OPENAI_API_KEY." in [e.value for e in at.error]
    assert "*Thinking...*" not in on_screen(at)
    assert turns(at) == [("user", QUESTION)]

    at.secrets["OPENAI_API_KEY"] = "sk-test-not-a-real-key"
    ask(at, QUESTION)
    assert turns(at) == [("user", QUESTION), ("assistant", ANSWER)]


@pytest.mark.parametrize("failure", FAILURES.values(), ids=FAILURES.keys())
def test_failed_answer_is_shown_as_error_and_not_saved(make_app, fake_openai, failure):
    at = make_app().run()
    fake_openai.reply = failure()
    ask(at, QUESTION)
    assert len(at.error) == 1
    assert "*Thinking...*" not in on_screen(at)
    assert turns(at) == [("user", QUESTION)]


@pytest.mark.parametrize(
    "failure",
    [*FAILURES.values(), *INTERRUPTIONS.values()],
    ids=[*FAILURES.keys(), *INTERRUPTIONS.keys()],
)
def test_unanswered_question_can_be_sent_again(make_app, fake_openai, failure):
    at = make_app().run()
    good_reply = fake_openai.reply
    fake_openai.reply = failure()
    ask(at, QUESTION)

    fake_openai.reply = good_reply
    ask(at, QUESTION)
    assert not at.warning
    assert turns(at) == [("user", QUESTION), ("assistant", ANSWER)]
    assert on_screen(at)[1:] == [QUESTION, ANSWER]
    assert sent(fake_openai.requests[-1]) == [("user", QUESTION)]


@pytest.mark.parametrize(
    "first, retry",
    [(QUESTION, f"  {QUESTION} "), (f"  {QUESTION} ", QUESTION)],
    ids=["spaces in retry", "spaces in first try"],
)
def test_retry_with_surrounding_spaces_is_the_same_question(make_app, fake_openai, first, retry):
    at = make_app().run()
    good_reply = fake_openai.reply
    fake_openai.reply = RuntimeError("boom")
    ask(at, first)

    fake_openai.reply = good_reply
    ask(at, retry)
    assert turns(at) == [("user", first), ("assistant", ANSWER)]
    assert on_screen(at)[1:] == [QUESTION, ANSWER]
    assert sent(fake_openai.requests[-1]) == [("user", first)]


@pytest.mark.parametrize("failure", FAILURES.values(), ids=FAILURES.keys())
def test_failed_answer_is_not_sent_with_the_next_question(make_app, fake_openai, failure):
    at = make_app().run()
    good_reply = fake_openai.reply
    fake_openai.reply = failure()
    ask(at, QUESTION)

    fake_openai.reply = good_reply
    ask(at, OTHER_QUESTION)
    assert sent(fake_openai.requests[-1]) == [("user", QUESTION), ("user", OTHER_QUESTION)]


def test_answered_question_is_refused_when_repeated(make_app, fake_openai):
    at = make_app().run()
    ask(at, QUESTION)
    ask(at, QUESTION)
    assert "You just asked that" in at.warning[0].value
    assert len(fake_openai.requests) == 1
    assert turns(at) == [("user", QUESTION), ("assistant", ANSWER)]


def test_clear_chat_allows_the_same_question_again(make_app, fake_openai):
    at = make_app().run()
    ask(at, QUESTION)
    next(b for b in at.button if b.label == "Clear Chat").click().run()
    assert turns(at) == []

    ask(at, QUESTION)
    assert not at.warning
    assert turns(at) == [("user", QUESTION), ("assistant", ANSWER)]


def test_each_request_has_system_prompt_first_then_the_chat_in_order(make_app, fake_openai):
    at = make_app().run()
    ask(at, QUESTION)
    ask(at, OTHER_QUESTION)
    for request in fake_openai.requests:
        roles = [m["role"] for m in request["messages"]]
        assert roles[:2] == ["system", "assistant"]
        assert roles.count("system") == 1
    assert sent(fake_openai.requests[0]) == [("user", QUESTION)]
    assert sent(fake_openai.requests[1]) == [
        ("user", QUESTION),
        ("assistant", ANSWER),
        ("user", OTHER_QUESTION),
    ]
