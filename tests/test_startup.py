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
        'SECRETS_ROTATED = "true"',
        "SECRETS_ROTATED = 1",
    ],
)
def test_only_toml_true_opens_the_gate(make_app, line):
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


def test_toml_true_opens_the_gate(make_app, secrets_file):
    secrets_file.write_text("SECRETS_ROTATED = true\n", encoding="utf-8")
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
