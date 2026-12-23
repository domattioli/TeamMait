"""Startup tests: secrets gate, login, demo key form and choice of API key."""

import pytest


# ---------- Choice of API key ----------
OPEN_GATE = {"SECRETS_ROTATED": True}
OWNER_KEY = {"SECRETS_ROTATED": True, "OPENAI_API_KEY": "sk-owner"}


def ask(at):
    at.chat_input[0].set_value("Which distress number was given?").run()
    assert not at.exception
    return at


def save_demo_key(at, key):
    at.text_input[0].set_value(key)
    at.button[0].click().run()
    assert not at.exception
    return at


def assert_key_form(at):
    """Only the key form is shown: a demo user without a key cannot reach the chat."""
    assert [t.label for t in at.text_input] == ["Enter your OpenAI API Key"]
    assert not at.chat_input
    assert "demo_api_key" not in at.session_state


def test_demo_login_asks_for_a_key(make_app):
    at = make_app(secrets=OWNER_KEY, logged_in=False).run()
    at.text_input[0].set_value("demo")
    at.text_input[1].set_value("demo")
    at.button[0].click().run()
    assert not at.exception
    assert at.session_state["is_demo_user"] is True
    assert at.info[0].value.startswith("**Demo Mode**")
    assert not at.chat_input


@pytest.mark.parametrize("pasted", ["sk-demo", " sk-demo", "sk-demo ", "\tsk-demo\n"])
def test_pasted_demo_key_is_used_without_surrounding_whitespace(make_app, fake_openai, pasted):
    at = make_app(secrets=OWNER_KEY, is_demo_user=True).run()
    save_demo_key(at, pasted)
    assert not at.error
    ask(at)
    assert fake_openai.keys == ["sk-demo"]


@pytest.mark.parametrize("pasted", ["", "   ", "demo", "sk"])
def test_invalid_demo_key_is_refused(make_app, pasted):
    at = make_app(secrets=OWNER_KEY, is_demo_user=True).run()
    save_demo_key(at, pasted)
    assert [e.value for e in at.error] == [
        "Please enter a valid OpenAI API key (starts with 'sk-')."
    ]
    assert_key_form(at)


def test_reset_makes_the_demo_user_enter_a_new_key(make_app, fake_openai):
    at = make_app(secrets=OWNER_KEY, is_demo_user=True, demo_api_key="sk-first").run()
    [reset] = [b for b in at.sidebar.button if b.label == "Reset API Key"]
    reset.click().run()
    assert not at.exception
    assert_key_form(at)
    save_demo_key(at, "sk-second")
    ask(at)
    assert fake_openai.keys == ["sk-second"]


def test_configured_user_gets_the_secret_key_before_the_environment(
    make_app, fake_openai, monkeypatch
):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-environment")
    ask(make_app(secrets=OWNER_KEY).run())
    assert fake_openai.keys == ["sk-owner"]


def test_environment_key_is_used_when_the_secret_is_missing(make_app, fake_openai, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-environment")
    ask(make_app(secrets=OPEN_GATE).run())
    assert fake_openai.keys == ["sk-environment"]


def test_missing_key_is_reported_and_no_request_is_made(make_app, fake_openai):
    at = ask(make_app(secrets=OPEN_GATE).run())
    assert "Missing OPENAI_API_KEY." in [e.value for e in at.error]
    assert fake_openai.keys == []
