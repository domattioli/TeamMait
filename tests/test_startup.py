"""Startup tests: secrets gate, login, demo key form and choice of API key."""

import pytest
import toml


# ---------- Secrets gate ----------
@pytest.fixture
def secrets_file(app_dir, monkeypatch):
    """Path of the only secrets.toml the app can read. The file does not exist yet."""
    import streamlit as st
    from streamlit import config
    from streamlit.runtime.secrets import Secrets

    path = app_dir / ".streamlit" / "secrets.toml"
    path.parent.mkdir()
    saved_paths = config.get_option("secrets.files")
    config.set_option("secrets.files", [str(path)])
    monkeypatch.setattr(st, "secrets", Secrets())
    yield path
    config.set_option("secrets.files", saved_paths)


def assert_disabled(at):
    """The visitor sees the disabled message and nothing else of the app."""
    assert not at.exception
    assert [e.value.splitlines()[0] for e in at.error] == [
        "**TeamMait is disabled: its secrets have expired.**"
    ]
    assert not at.title
    assert not at.button
    assert not at.text_input
    assert not at.chat_input


def test_missing_secrets_file_shows_disabled_message(make_app, secrets_file):
    assert_disabled(make_app(secrets=None).run())


def test_unreadable_secrets_file_shows_disabled_message(make_app, secrets_file, capfd):
    secrets_file.write_text(
        "SECRETS_ROTATED = true\nOPENAI_API_KEY = unquoted-value\n", encoding="utf-8"
    )
    at = make_app(secrets=None).run()
    assert_disabled(at)
    assert "unquoted-value" not in at.error[0].value
    assert "secrets could not be read" in capfd.readouterr().err


def test_secrets_file_that_is_not_utf8_shows_disabled_message(make_app, secrets_file):
    secrets_file.write_bytes('SECRETS_ROTATED = true\nNOTE = "caf\u00e9"\n'.encode("latin-1"))
    assert_disabled(make_app(secrets=None).run())


@pytest.mark.parametrize(
    "line",
    [
        "",
        "SECRETS_ROTATED = false",
        'SECRETS_ROTATED = "false"',
        'SECRETS_ROTATED = "no"',
        'SECRETS_ROTATED = ""',
        'SECRETS_ROTATED = "not true"',
        "SECRETS_ROTATED = 1",
    ],
)
def test_every_other_value_keeps_the_gate_closed(make_app, line):
    secrets = toml.loads(line + '\nOPENAI_API_KEY = "sk-old"\n')
    assert_disabled(make_app(secrets=secrets).run())


def test_disabled_message_says_where_the_line_goes(make_app):
    """TOML puts a line that follows ``[credentials]`` inside that table."""
    secrets = toml.loads(
        '[credentials]\nusers = [{ username = "ada", password = "pw" }]\n'
        "SECRETS_ROTATED = true\n"
    )
    at = make_app(secrets=secrets).run()
    assert_disabled(at)
    assert "above `[credentials]`" in at.error[0].value


@pytest.mark.parametrize("value", ["true", '"true"'])
def test_true_with_or_without_quotes_opens_the_gate(make_app, secrets_file, value):
    secrets_file.write_text(f"SECRETS_ROTATED = {value}\n", encoding="utf-8")
    at = make_app(secrets=None).run()
    assert not at.exception
    assert not at.error
    assert at.title[0].value == "TeamMait"


# ---------- Login dialog ----------
def test_login_dialog_cannot_be_closed(make_app):
    """The page behind the dialog is empty, so closing it would leave no way to log in."""
    at = make_app(logged_in=False).run()
    [dialog] = at.get("dialog")
    assert dialog.proto.dialog.title == "Login"
    assert not dialog.proto.dialog.dismissible
    assert not at.title
    assert not at.chat_input


# ---------- Login ----------
def open_login(make_app, credentials):
    """App at the login dialog, with ``credentials`` parsed the way Streamlit does it."""
    secrets = toml.loads('SECRETS_ROTATED = true\nOPENAI_API_KEY = "sk-owner"\n' + credentials)
    return make_app(secrets=secrets, logged_in=False).run()


def log_in(at, username, password):
    at.text_input[0].set_value(username)
    at.text_input[1].set_value(password)
    at.button[0].click().run()
    assert not at.exception
    return at


def assert_refused(at):
    assert [e.value for e in at.error] == ["Invalid credentials. Please try again."]
    assert "user_info" not in at.session_state
    # The dialog is still open for another try.
    assert [b.label for b in at.button] == ["Login"]


USERS_ARRAY = """
[credentials]
users = [
    { username = "ada", password = "pw" },
    { username = "bo", password = "other" }
]
"""
USERS_TABLES = """
[[credentials.users]]
username = "ada"
password = "pw"
[[credentials.users]]
username = "bo"
password = "other"
"""


@pytest.mark.parametrize("credentials", [USERS_ARRAY, USERS_TABLES], ids=["array", "tables"])
def test_configured_user_logs_in_and_is_not_a_demo_user(make_app, credentials):
    at = log_in(open_login(make_app, credentials), "bo", "other")
    assert at.session_state["username"] == "bo"
    assert at.session_state["is_demo_user"] is False
    assert at.title[0].value == "TeamMait"
    assert at.sidebar.markdown[0].value == "**User:** bo"
    assert "Reset API Key" not in [b.label for b in at.button]


@pytest.mark.parametrize(
    "username, password", [("ada", "other"), ("ada", "PW"), ("cy", "pw"), ("demo", "pw")]
)
def test_wrong_credentials_are_refused(make_app, username, password, capfd):
    assert_refused(log_in(open_login(make_app, USERS_ARRAY), username, password))
    # The secrets are fine, so the log must not blame them.
    assert "malformed" not in capfd.readouterr().err


def test_user_entry_without_password_cannot_log_in(make_app):
    at = open_login(make_app, '[credentials]\nusers = [{ username = "ada" }]')
    assert_refused(log_in(at, "ada", "None"))
    log_in(at, "ada", "")
    assert [e.value for e in at.error] == ["Username and password are required."]
    assert "user_info" not in at.session_state


@pytest.mark.parametrize(
    "credentials",
    [
        'credentials = "ada-7Q"',
        '[credentials]\nusers = "ada-7Q"',
        "[credentials]\nusers = 5",
        '[credentials]\nusers = ["ada-7Q", "pw-9Z"]',
        '[credentials]\nusers = [["ada-7Q", "pw-9Z"]]',
        '[credentials]\nusers = { username = "ada-7Q", password = "pw-9Z" }',
        '[credentials.users]\nada-7Q = "pw-9Z"',
    ],
)
def test_malformed_users_are_refused_and_logged_without_their_values(
    make_app, credentials, capfd
):
    assert_refused(log_in(open_login(make_app, credentials), "ada-7Q", "pw-9Z"))
    log = capfd.readouterr().err
    [line] = [line for line in log.splitlines() if "malformed" in line]
    assert '[credentials] users = [{ username = "...", password = "..." }]' in line
    assert "ada-7Q" not in log
    assert "pw-9Z" not in log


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
