"""End-to-end smoke tests: Home.py runs, answers, and never leaves the sandbox."""


def test_app_renders_with_welcome_message(make_app):
    at = make_app().run()
    assert not at.exception
    assert at.title[0].value == "TeamMait"
    assert [m.name for m in at.chat_message] == ["assistant"]


def test_question_is_answered_and_kept_in_history(make_app, fake_openai):
    at = make_app().run()
    at.chat_input[0].set_value("Which distress number was given?").run()
    assert not at.exception
    roles = [m["role"] for m in at.session_state["messages"]]
    assert roles == ["assistant", "user", "assistant"]
    assert at.session_state["messages"][-1]["content"] == (
        "It appears the therapist checked distress [Line 3]."
    )
    assert len(fake_openai.requests) == 1


def test_gate_keeps_app_disabled_until_secrets_are_rotated(make_app):
    at = make_app(secrets={"OPENAI_API_KEY": "sk-old"}).run()
    assert not at.exception
    assert "TeamMait is disabled" in at.error[0].value
    assert not at.title
    assert not at.chat_input
