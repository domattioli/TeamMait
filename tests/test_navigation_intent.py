"""InputParser.detect_navigation_intent: who wants to move on, and who is asking about the session."""

import pytest

from utils.input_parser import InputParser


@pytest.mark.parametrize(
    "text",
    [
        # The examples promised by the function's docstring.
        "next",
        "im ready for the next one",
        "lets move to the next",
        "ready to proceed",
        "done, moving on",
        "ok next",
        "advance to the next observation",
        # The same requests with ordinary punctuation and capitals.
        "Next.",
        "skip!",
        "done, next",
        "Ok, next",
        # Requests phrased as a question.
        "Can we move on?",
        "How do I move on?",
        "why can't I move on?",
        "where do I click to move on?",
        "when can we move on?",
        "The client did well. Can we move on?",
        "What a session, let's move on",
    ],
)
def test_request_to_move_on_is_detected(text):
    assert InputParser.detect_navigation_intent(text) is True


@pytest.mark.parametrize("text", ["let's go", "let's continue", "that's it"])
def test_curly_apostrophe_reads_like_a_straight_one(text):
    assert InputParser.detect_navigation_intent(text) is True
    assert InputParser.detect_navigation_intent(text.replace("'", "\u2019")) is True


@pytest.mark.parametrize(
    "text",
    [
        "Why did the therapist move on so fast?",
        "why did the therapist move on so fast",
        "What does the next one show?",
        "what does the next one show",
        "Is the client ready to proceed?",
        "Can you explain what the client says next?",
        "How can I complete this, and what should I do next?",
        "What did the therapist say? He was ready to continue.",
    ],
)
def test_question_about_the_session_is_not_navigation(text):
    assert InputParser.detect_navigation_intent(text) is False


@pytest.mark.parametrize(
    "text",
    [
        "She should remove one item",  # "move on" inside "remove one"
        "That was a slow move. On reflection it helped.",
        "That was a bold move, on balance",
        "ready",
        "",
    ],
)
def test_phrase_must_match_whole_words(text):
    assert InputParser.detect_navigation_intent(text) is False


@pytest.mark.parametrize(
    "text",
    [
        "I need help, I am ready to go",
        "I wonder how to proceed, I am done",
        "Please explain that before we continue, I am not ready",
        "What can I do to proceed, I am ready",
        "Tell me more before we go forward",
        "Are we done or should we continue with the breathing?",
    ],
)
def test_request_for_help_or_an_answer_is_not_navigation(text):
    assert InputParser.detect_navigation_intent(text) is False


@pytest.mark.parametrize(
    "text",
    [
        "That was helpful, ready to continue",  # "help" inside "helpful"
        "You showed me enough, ready to continue",  # "how" inside "showed"
        "We can continue, I am done",  # "do" inside "done"
        "You explained it well, ready to continue",  # "explain" inside "explained"
    ],
)
def test_help_words_inside_other_words_do_not_hide_a_request(text):
    assert InputParser.detect_navigation_intent(text) is True
