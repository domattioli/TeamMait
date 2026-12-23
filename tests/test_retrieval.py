"""What the app looks up in its document store and sends to the model."""

import json

import pytest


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


def write_transcript(app_dir, turns):
    path = app_dir / "doc" / "RAG" / "116_P8_conversation.json"
    path.write_text(json.dumps({"full_conversation": turns}), encoding="utf-8")


def stored_documents():
    """Everything in the app's document store, by id."""
    import chromadb

    records = chromadb.PersistentClient(path="./rag_store").get_collection("therapy").get()
    return dict(zip(records["ids"], records["documents"]))


@pytest.fixture
def embedded(monkeypatch):
    """List of every document text that was embedded for storage or search."""
    from chromadb.utils import embedding_functions

    seen = []
    base = embedding_functions.SentenceTransformerEmbeddingFunction

    class Recording(base):
        def __call__(self, input):
            seen.extend(input)
            return super().__call__(input)

    monkeypatch.setattr(embedding_functions, "SentenceTransformerEmbeddingFunction", Recording)
    return seen


@pytest.mark.parametrize("restart", [True, False], ids=["after-restart", "while-running"])
def test_edited_transcript_replaces_the_stored_one(
    make_app, fake_openai, app_dir, fake_turns, restart
):
    at = make_app().run()
    # One new turn at the top moves every line number by one.
    write_transcript(app_dir, ["Therapist: The recorder is on."] + fake_turns)
    if restart:
        at = make_app()
    at.run()
    ask(at, "The stairs are wet and the lantern is humming")
    context = session_context(fake_openai)
    assert "[Line 7] Client: The stairs are wet and the lantern is humming." in context
    assert "[Line 6] Client: The stairs" not in context
    assert len(stored_documents()) == len(fake_turns) + 1


def test_removed_files_leave_the_store(make_app, fake_openai, app_dir, fake_turns):
    write_metadata(app_dir, "116_P8", "glassblower")
    make_app().run()
    assert any("glassblower" in text for text in stored_documents().values())
    (app_dir / "doc/RAG/supporting_documents/116_P8_metadata.json").unlink()
    write_transcript(app_dir, fake_turns[:3])
    at = make_app().run()
    assert sorted(stored_documents()) == ["ref_0", "ref_1", "ref_2"]
    ask(at, "glassblower lantern shoulders")
    context = session_context(fake_openai)
    assert "glassblower" not in context
    assert "shoulders are tight" not in context


def test_store_left_by_an_older_version_is_brought_up_to_date(make_app, app_dir, fake_turns):
    import chromadb
    from chromadb.utils import embedding_functions
    from docx import Document

    old = chromadb.PersistentClient(path="./rag_store").create_collection(
        "therapy",
        embedding_function=embedding_functions.SentenceTransformerEmbeddingFunction(),
    )
    old.add(ids=["ref_0", "supp_json_old"], documents=["[Line 1] Client: Outdated.", "Outdated."])
    form = Document()
    form.add_paragraph("Rate whether the therapist asked for a distress number.")
    form.save(app_dir / "doc/RAG/supporting_documents/form.docx")

    make_app().run()
    stored = stored_documents()
    assert stored["supp_form.docx"] == "Rate whether the therapist asked for a distress number."
    assert stored["ref_0"] == f"[Line 1] {fake_turns[0]}"
    assert not any("Outdated" in text for text in stored.values())


def test_only_changed_documents_are_embedded_again(make_app, app_dir, fake_turns, embedded):
    make_app().run()
    assert len(embedded) == len(fake_turns)
    embedded.clear()
    make_app().run()
    assert embedded == []
    write_transcript(app_dir, fake_turns[:-1] + ["Client: The lantern went dark."])
    make_app().run()
    assert embedded == ["[Line 8] Client: The lantern went dark."]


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
    make_app, fake_openai, monkeypatch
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
    assert "no transcript lines are available" in session_context(fake_openai)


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


def test_switching_the_session_and_back_switches_the_store(make_app, app_dir, fake_turns):
    """SESSION_ID is edited in Home.py while the server keeps running."""
    other = app_dir / "doc" / "RAG" / "281_P10_conversation.json"
    other.write_text(json.dumps({"full_conversation": ["Client: Another person."]}), encoding="utf-8")
    home = app_dir / "Home.py"
    original = home.read_text(encoding="utf-8")
    at = make_app().run()

    home.write_text(original.replace('"116_P8"', '"281_P10"'), encoding="utf-8")
    at.run()
    assert stored_documents() == {"ref_0": "[Line 1] Client: Another person."}

    home.write_text(original, encoding="utf-8")
    at.run()
    assert len(stored_documents()) == len(fake_turns)
    assert "Another person" not in stored_documents()["ref_0"]


def test_file_added_and_removed_while_running_leaves_the_store(make_app, app_dir, fake_turns):
    at = make_app().run()
    write_metadata(app_dir, "116_P8", "glassblower")
    at.run()
    assert "supp_116_P8_metadata.json" in stored_documents()
    (app_dir / "doc/RAG/supporting_documents/116_P8_metadata.json").unlink()
    at.run()
    assert len(stored_documents()) == len(fake_turns)
