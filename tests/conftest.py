"""Shared fixtures for the TeamMait test suite.

Nothing here touches the network, a real model, or the tracked ``rag_store``:

* ``app_dir`` is a throwaway copy of the app's code and ``doc/`` folder with an
  invented transcript, and it is the working directory while a test runs.
* The sentence-transformer embedding is replaced by a deterministic
  bag-of-words hash, so ChromaDB runs for real on a temporary directory.
* The OpenAI client is replaced by ``FakeOpenAI``, which records every request
  and streams scripted chunks.
"""

import json
import shutil
import sys
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

REAL_TRANSCRIPT = "116_P8_conversation.json"

# Invented text only. Never paste a real transcript here.
FAKE_TURNS = [
    "Therapist: Welcome back. Shall we begin with the lighthouse exercise?",
    "Client: Yes. I practised the breathing on Tuesday.",
    "Therapist: What number would you give your distress right now?",
    "Client: Around forty.",
    "Therapist: Close your eyes and describe the lighthouse stairs.",
    "Client: The stairs are wet and the lantern is humming.",
    "Therapist: Stay with the lantern. What do you notice?",
    "Client: My shoulders are tight, maybe seventy now.",
]


class FakeEmbedding:
    """Deterministic stand-in for SentenceTransformerEmbeddingFunction."""

    DIM = 384

    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, input):
        vectors = []
        for text in input:
            vec = np.zeros(self.DIM, dtype=np.float32)
            for word in "".join(c if c.isalnum() else " " for c in text.lower()).split():
                vec[zlib.crc32(word.encode()) % self.DIM] += 1.0
            norm = np.linalg.norm(vec)
            vectors.append(vec / norm if norm else vec + 1e-6)
        return vectors

    @staticmethod
    def name():
        return "sentence_transformer"

    @staticmethod
    def build_from_config(config):
        return FakeEmbedding()

    def get_config(self):
        return {"model_name": "fake", "device": "cpu", "normalize_embeddings": False}

    def default_space(self):
        return "l2"

    def supported_spaces(self):
        return ["l2", "cosine", "ip"]

    def is_legacy(self):
        return False

    def validate_config_update(self, old_config, new_config):
        return None


class FakeOpenAI:
    """Scripted OpenAI client.

    ``FakeOpenAI.reply`` is the list of text chunks to stream, or an exception
    to raise. ``FakeOpenAI.requests`` and ``FakeOpenAI.keys`` record the calls.
    """

    reply = ["It appears ", "the therapist checked distress [Line 3]."]
    requests = []
    keys = []

    def __init__(self, api_key=None, **kwargs):
        type(self).keys.append(api_key)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    @classmethod
    def reset(cls):
        cls.reply = ["It appears ", "the therapist checked distress [Line 3]."]
        cls.requests = []
        cls.keys = []

    def _create(self, **kwargs):
        cls = type(self)
        cls.requests.append(json.loads(json.dumps(kwargs)))
        if isinstance(cls.reply, Exception):
            raise cls.reply
        if kwargs.get("stream"):
            return iter(
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=c))])
                for c in cls.reply
            )
        text = "".join(cls.reply)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


@pytest.fixture(autouse=True)
def _no_real_services(monkeypatch):
    """Block real keys, telemetry, embeddings and OpenAI for every test."""
    import openai
    from chromadb.utils import embedding_functions

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "False")
    FakeOpenAI.reset()
    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)
    monkeypatch.setattr(
        embedding_functions, "SentenceTransformerEmbeddingFunction", FakeEmbedding
    )


@pytest.fixture
def app_dir(tmp_path, monkeypatch):
    """Copy of the app with an invented transcript; becomes the working directory."""
    root = tmp_path / "app"
    root.mkdir()
    shutil.copy(REPO_ROOT / "Home.py", root / "Home.py")
    shutil.copytree(
        REPO_ROOT / "utils", root / "utils", ignore=shutil.ignore_patterns("__pycache__")
    )
    rag = root / "doc" / "RAG"
    (rag / "supporting_documents").mkdir(parents=True)
    (rag / REAL_TRANSCRIPT).write_text(
        json.dumps({"full_conversation": FAKE_TURNS}), encoding="utf-8"
    )
    monkeypatch.chdir(root)
    return root


@pytest.fixture
def make_app(app_dir, monkeypatch):
    """Factory for a Streamlit ``AppTest`` of ``Home.py``.

    ``secrets=None`` leaves the app without any secrets file. By default the
    secrets-rotation gate is open and ``ada``/``pw`` can log in.
    """
    import streamlit as st
    from chromadb.api.shared_system_client import SharedSystemClient
    from streamlit.testing.v1 import AppTest

    default = {
        "SECRETS_ROTATED": True,
        "OPENAI_API_KEY": "sk-test-not-a-real-key",
        "credentials": {"users": [{"username": "ada", "password": "pw"}]},
    }

    def factory(secrets=default, logged_in=True, **session_state):
        st.cache_resource.clear()
        SharedSystemClient.clear_system_cache()
        at = AppTest.from_file(str(app_dir / "Home.py"), default_timeout=30)
        if secrets is not None:
            for key, value in secrets.items():
                at.secrets[key] = value
        if logged_in:
            at.session_state["username"] = "ada"
            at.session_state["user_info"] = {"username": "ada"}
        for key, value in session_state.items():
            at.session_state[key] = value
        return at

    yield factory
    st.cache_resource.clear()
    SharedSystemClient.clear_system_cache()


@pytest.fixture
def fake_openai():
    return FakeOpenAI


@pytest.fixture
def fake_turns():
    return list(FAKE_TURNS)
