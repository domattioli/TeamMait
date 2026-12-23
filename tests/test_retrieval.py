"""What the app looks up in its document store and sends to the model."""

import json


def ask(at, question):
    return at.chat_input[0].set_value(question).run()


def session_context(fake_openai):
    """The retrieved text in the system prompt of the latest model request."""
    system_prompt = fake_openai.requests[-1]["messages"][0]["content"]
    return system_prompt.split("\n\nSession context:\n", 1)[1]


def write_metadata(app_dir, session_id, occupation):
    path = app_dir / "doc" / "RAG" / "supporting_documents" / f"{session_id}_metadata.json"
    path.write_text(json.dumps({"client_profile": {"occupation": occupation}}), encoding="utf-8")


def test_metadata_of_another_client_never_reaches_the_model(make_app, fake_openai, app_dir):
    write_metadata(app_dir, "116_P8", "glassblower")
    write_metadata(app_dir, "281_P10", "zeppelin pilot")
    at = make_app().run()
    ask(at, "Is the client occupation glassblower or zeppelin pilot?")
    context = session_context(fake_openai)
    assert "glassblower" in context
    assert "zeppelin" not in context


def test_other_documents_are_not_glued_to_a_transcript_line(
    make_app, fake_openai, app_dir, fake_turns
):
    write_metadata(app_dir, "116_P8", "glassblower")
    at = make_app().run()
    ask(at, "Which client profile occupation: glassblower? Any lantern?")
    passages = session_context(fake_openai).split("\n")
    assert len(passages) == 5
    numbered = {f"[Line {n}] {turn}" for n, turn in enumerate(fake_turns, start=1)}
    others = [p for p in passages if p not in numbered]
    assert others == ["{'client_profile': {'occupation': 'glassblower'}}"]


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
