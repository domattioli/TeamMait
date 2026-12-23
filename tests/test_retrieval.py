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
