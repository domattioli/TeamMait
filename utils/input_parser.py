"""
Input Parser: Utility module for message buffer, help text, and intent detection.
"""

import logging
import re
from typing import Optional

logger = logging.getLogger(__name__)


class InputParser:
    """Provides help text and intent detection for users."""

    # Keywords that indicate intent to move to next observation
    NAVIGATION_INTENT_KEYWORDS = {
        "ready", "prepared", "next", "move", "proceed", "advance",
        "forward", "go", "continue", "let's", "lets", "done", "finished",
        "complete", "done with"
    }

    # High-confidence phrases that indicate intent to move to next observation
    NAVIGATION_INTENT_PHRASES = {
        "ready to move on",
        "ready to proceed",
        "ready for next",
        "let's move on",
        "move on",
        "go to next",
        "go next",
        "that's it",
        "done with this",
        "finished with this",
        "moving on",
        "next please",
        "ok next",
        "alright next",
        "ready for the next",
        "ready for the next one",
        "next one",
    }

    # A question with one of these words is about the session, not a request to move on
    SESSION_QUESTION_WORDS = re.compile(
        r"\b(why|what|when|where|who|which|therapist|client|patient|he|she|they)\b"
    )

    @staticmethod
    def _asks_about_session(sentence: str) -> bool:
        """True for a question such as "why did the therapist move on", with or without a "?"."""
        is_question = "?" in sentence or re.match(
            r"\s*(why|how|what (do|does|did|is|was))\b", sentence
        )
        # "Why can't I move on?" is about the user, not about the session
        about_user = re.search(r"\b(i|we)\b", sentence)
        return bool(
            is_question
            and not about_user
            and InputParser.SESSION_QUESTION_WORDS.search(sentence)
        )

    @staticmethod
    def detect_navigation_intent(text: str) -> bool:
        """
        Detect if user is expressing intent to move to the next observation.
        Uses keyword-based semantic detection rather than hardcoded phrases.
        
        Examples that would be detected:
        - "next" (single word)
        - "im ready for the next one"
        - "lets move to the next"
        - "ready to proceed"
        - "done, moving on"
        - "ok next"
        - "advance to the next observation"
        
        Args:
            text: Lowercase user input
            
        Returns:
            True if navigation intent is detected, False otherwise
        """
        # Phones type curly apostrophes
        cleaned_lower = " ".join(text.lower().replace("\u2019", "'").split())
        # "ok, next" means "ok next"
        cleaned_lower = cleaned_lower.replace(", next", " next")
        
        # Leave out questions about the session: they may contain a navigation phrase
        sentences = re.findall(r"[^.!?]+[.!?]*", cleaned_lower)
        cleaned_lower = "".join(s for s in sentences if not InputParser._asks_about_session(s))
        # Split text into words for analysis
        word_list = re.findall(r"[\w']+", cleaned_lower)
        
        # Special case: single word "next" or "skip"
        if word_list in (["next"], ["skip"]):
            return True
        
        # First pass: Check high-confidence phrase list
        for phrase in InputParser.NAVIGATION_INTENT_PHRASES:
            if re.search(rf"\b{re.escape(phrase)}\b", cleaned_lower):
                return True
        
        # Second pass: keyword-based semantic detection
        words = set(word_list)
        
        # Count how many navigation keywords are present
        keyword_matches = words & InputParser.NAVIGATION_INTENT_KEYWORDS
        
        # Need at least 2 intent keywords to avoid false positives
        # This prevents triggering on single words like "ready" or "next"
        if len(keyword_matches) < 2:
            return False
        
        # Additional check: avoid triggering on "help" related queries
        if words & {"help", "how"} or {"can", "do"} <= words:
            return False
        
        # Avoid triggering if user is clearly asking a question about observation
        # (in the full text, because questions about the session are gone from cleaned_lower)
        if "?" in text or "tell me" in cleaned_lower or "explain" in words:
            return False
        
        return True

    @staticmethod
    def get_help_message() -> str:
        """Get help text for user."""
        return """
**Navigation:**
- **Next button** → Move to the next observation
- **Help button** → Show this help message

**How to use:**
- Type a question or response to discuss the current observation
- Your responses can be as detailed or brief as you like
- The AI will provide feedback based on the therapy session transcript
- Click **⏩ Next** when you're ready to move forward

**Important rules:**
- You can only move **forward** through observations (required for the study)
- You can revisit previous observations during the review phase
- You have **20 minutes total** for the entire session across all observations
- Manage your time strategically

**All your responses are automatically saved.**
"""

    @staticmethod
    def get_navigation_redirect_message() -> str:
        """Get message to redirect user to Next button when they express navigation intent."""
        return """
Looking to move forward? Click the **⏩ Next** button in the sidebar to proceed to the next observation!

Or, if you have more thoughts on this observation, feel free to share them below.
"""


class MessageBuffer:
    """Manages user messages to prevent duplicates and detect near-duplicates."""

    def __init__(self):
        self.last_message = None
        self.last_message_hash = None

    def add_message(self, message: str) -> tuple[bool, bool]:
        """
        Add message to buffer.

        A near-duplicate is not kept: the next message is compared with the last
        one that was accepted.

        Returns: (is_new, is_near_duplicate)
        - is_new: False if exact duplicate
        - is_near_duplicate: True if >90% similar to last message and all numbers
          are the same ("line 3" and "line 7" are different questions)
        """
        import re
        from difflib import SequenceMatcher
        
        msg_hash = hash(message.strip())

        if msg_hash == self.last_message_hash:
            logger.warning("Exact duplicate message detected")
            return False, False

        # Check for near-duplicates (>90% similarity)
        if self.last_message and re.findall(r"\d+", self.last_message) == re.findall(r"\d+", message):
            similarity = SequenceMatcher(None, self.last_message.lower(), message.lower()).ratio()
            if similarity > 0.9:
                logger.warning(f"Near-duplicate detected: {similarity:.1%} similar")
                return True, True

        self.last_message = message
        self.last_message_hash = msg_hash
        return True, False

    def clear(self):
        """Clear buffer."""
        self.last_message = None
        self.last_message_hash = None
