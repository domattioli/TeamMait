"""Startup tests: secrets gate, login, demo key form and choice of API key."""


# ---------- Login dialog ----------
def test_login_dialog_cannot_be_closed(make_app):
    """The page behind the dialog is empty, so closing it would leave no way to log in."""
    at = make_app(logged_in=False).run()
    [dialog] = at.get("dialog")
    assert dialog.proto.dialog.title == "Login"
    assert not dialog.proto.dialog.dismissible
    assert not at.title
    assert not at.chat_input
