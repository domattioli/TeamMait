"""
Session Manager: Persistent storage for chat sessions.
Simplified version for the core TeamMait application.
"""

import json
import os
import logging
from datetime import datetime, timedelta
from pathlib import Path, PurePath
from typing import Dict, List, Optional
from uuid import uuid4

logger = logging.getLogger(__name__)


class SessionManager:
    """Manages persistent session storage for chat sessions.

    Every method raises ValueError for a username or session id that would
    point at another folder.
    """

    STORAGE_DIR = Path("user_sessions")
    SESSION_TIMEOUT_HOURS = 24

    @classmethod
    def _session_file(cls, username: str, session_id: str, kind: str) -> Path:
        """Path of one of a session's files, without creating anything."""
        folders = username.replace(os.sep, "/").split("/")
        filename = f"{session_id}_{kind}.json"
        if (
            any(folder in ("", ".", "..") for folder in folders)
            or PurePath(username).drive
            or PurePath(filename).name != filename
        ):
            raise ValueError(
                f"Unusable username or session id: {username!r}, {session_id!r}"
            )
        return cls.STORAGE_DIR / username / filename

    @staticmethod
    def _write_json(path: Path, data: Dict) -> None:
        """Replace a file in one step, so a failed or interrupted save keeps the old one."""
        path.parent.mkdir(parents=True, exist_ok=True)
        # A unique name keeps two simultaneous saves out of each other's file.
        temp_path = path.with_name(f".{uuid4().hex}.tmp")
        try:
            with open(temp_path, "x") as f:
                json.dump(data, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)

    @staticmethod
    def _check_conversations(conversations: Dict) -> None:
        """Raise ValueError unless this is a dict whose "messages", if any, is a list."""
        if not isinstance(conversations, dict) or not isinstance(
            conversations.get("messages", []), (list, tuple)
        ):
            raise ValueError('conversations must be a dict with a list in "messages"')

    @staticmethod
    def _set_aside(path: Path) -> None:
        """Rename a file that cannot be read, so the next save does not replace the only copy."""
        kept_path = path.with_name(f"{path.name}.{uuid4().hex}.unreadable")
        try:
            os.replace(path, kept_path)
            logger.error(f"Kept the unreadable file as {kept_path}")
        except OSError as e:
            logger.error(f"Failed to set the unreadable file aside: {e}")

    @classmethod
    def create_session(cls, username: str, session_id: str) -> Dict:
        """Create and initialize a new session.

        Raises FileExistsError if this user already has a session with this id.
        """
        metadata = {
            "session_id": session_id,
            "username": username,
            "created_at": datetime.now().isoformat(),
            "last_activity": datetime.now().isoformat(),
            "status": "active",
        }

        metadata_path = cls._session_file(username, session_id, "metadata")
        conversations_path = cls._session_file(username, session_id, "conversations")
        metadata_path.parent.mkdir(parents=True, exist_ok=True)

        created = []
        try:
            for path, data in (
                (conversations_path, {"messages": []}),
                (metadata_path, metadata),
            ):
                # Mode "x" refuses to open a file that already exists.
                with open(path, "x") as f:
                    created.append(path)
                    json.dump(data, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to create session files: {e}")
            for path in created:
                path.unlink()
            raise

        logger.info(f"Created session {session_id} for user {username}")
        return metadata

    @classmethod
    def load_session_metadata(cls, username: str, session_id: str) -> Optional[Dict]:
        """Load session metadata."""
        metadata_path = cls._session_file(username, session_id, "metadata")

        if not metadata_path.exists():
            return None

        try:
            with open(metadata_path, "r") as f:
                metadata = json.load(f)
                
                # Check if session has timed out
                last_activity = datetime.fromisoformat(metadata["last_activity"])
                age = datetime.now() - last_activity
                
                if age > timedelta(hours=cls.SESSION_TIMEOUT_HOURS):
                    if metadata.get("status") == "active":
                        metadata["status"] = "timeout"
                        cls.save_session_metadata(username, session_id, metadata)
                    return None
                
                return metadata
        except Exception as e:
            logger.error(f"Failed to load session metadata: {e}")
            return None

    @classmethod
    def save_session_metadata(cls, username: str, session_id: str, metadata: Dict) -> bool:
        """Save session metadata."""
        metadata_path = cls._session_file(username, session_id, "metadata")

        try:
            cls._write_json(metadata_path, metadata)
            return True
        except Exception as e:
            logger.error(f"Failed to save session metadata: {e}")
            return False

    @classmethod
    def load_conversations(cls, username: str, session_id: str) -> Dict[str, List]:
        """Load conversation history. The result always has a "messages" list.

        A file that cannot be read is renamed, not lost, and counts as empty.
        """
        conversations_path = cls._session_file(username, session_id, "conversations")

        if not conversations_path.exists():
            return {"messages": []}

        try:
            with open(conversations_path, "r") as f:
                conversations = json.load(f)
            cls._check_conversations(conversations)
            conversations.setdefault("messages", [])
            return conversations
        except Exception as e:
            logger.error(f"Failed to load conversations: {e}")
            cls._set_aside(conversations_path)
            return {"messages": []}

    @classmethod
    def save_conversations(cls, username: str, session_id: str, conversations: Dict) -> bool:
        """Save conversation history."""
        conversations_path = cls._session_file(username, session_id, "conversations")

        try:
            cls._check_conversations(conversations)
            cls._write_json(conversations_path, conversations)
            return True
        except Exception as e:
            logger.error(f"Failed to save conversations: {e}")
            return False

    @classmethod
    def update_session_activity(cls, username: str, session_id: str) -> bool:
        """Update last activity timestamp."""
        metadata = cls.load_session_metadata(username, session_id)
        if metadata and metadata.get("status") == "active":
            metadata["last_activity"] = datetime.now().isoformat()
            return cls.save_session_metadata(username, session_id, metadata)
        return False

    @classmethod
    def session_exists(cls, username: str, session_id: str) -> bool:
        """Check if a session exists and is still valid."""
        metadata = cls.load_session_metadata(username, session_id)
        return metadata is not None and metadata.get("status") == "active"
