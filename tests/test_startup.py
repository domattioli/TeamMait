"""Startup tests: secrets gate, login, demo key form and choice of API key."""

import pytest
import toml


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
