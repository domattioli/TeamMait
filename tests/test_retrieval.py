"""What the app looks up in its document store and sends to the model."""

import json


def ask(at, question):
    return at.chat_input[0].set_value(question).run()


def session_context(fake_openai):
    """The retrieved text in the system prompt of the latest model request."""
    system_prompt = fake_openai.requests[-1]["messages"][0]["content"]
    return system_prompt.split("\n\nSession context:\n", 1)[1]


def test_failed_search_is_reported_to_the_user_and_the_model(
    make_app, fake_openai, monkeypatch, caplog
):
    from chromadb.api.models.Collection import Collection

    def broken_query(*args, **kwargs):
        raise RuntimeError("hnsw segment reader: nothing found on disk")

    at = make_app().run()
    monkeypatch.setattr(Collection, "query", broken_query)
    ask(at, "What did the client say about the lantern?")
    assert not at.exception
    assert [w.value for w in at.warning] == [
        "The transcript search failed. This answer is not based on the session transcript."
    ]
    context = session_context(fake_openai)
    assert "no transcript lines are available" in context
    assert "do not cite" in context
    # The server log is the only place that names the cause.
    assert "hnsw segment reader: nothing found on disk" in caplog.text


def test_store_with_fewer_documents_than_requested_returns_them_all(
    make_app, fake_openai, app_dir
):
    turns = ["Therapist: Is the kettle on?", "Client: It whistled."]
    path = app_dir / "doc" / "RAG" / "116_P8_conversation.json"
    path.write_text(json.dumps({"full_conversation": turns}), encoding="utf-8")
    at = make_app().run()
    ask(at, "Tell me about the kettle.")
    context = session_context(fake_openai)
    assert "[Line 1] Therapist: Is the kettle on?" in context
    assert "[Line 2] Client: It whistled." in context
    assert not at.warning
