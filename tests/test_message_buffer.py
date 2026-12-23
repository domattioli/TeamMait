"""MessageBuffer: which questions the chat refuses as repeats."""

import pytest

from utils.input_parser import MessageBuffer

NEW = (True, False)
EXACT_REPEAT = (False, False)
NEAR_REPEAT = (True, True)


def test_repeats_of_the_last_question_are_recognised():
    buffer = MessageBuffer()
    assert buffer.add_message("What did the therapist do in line 3?") == NEW
    assert buffer.add_message(" What did the therapist do in line 3? ") == EXACT_REPEAT
    assert buffer.add_message("what did the therapist do in line 3") == NEAR_REPEAT


@pytest.mark.parametrize(
    "first, second",
    [
        ("What did the therapist do in line 3?", "What did the therapist do in line 7?"),
        ("What did the therapist do in line 3?", "What did the therapist do in line 31?"),
        ("Summarise what happened in lines 3-7", "Summarise what happened in lines 3-9"),
        ("What did the therapist do in lines 1-2?", "What did the therapist do in line 12?"),
        ("What did the therapist do in this line?", "What did the therapist do in this line 7?"),
    ],
)
def test_questions_with_different_numbers_are_different(first, second):
    buffer = MessageBuffer()
    buffer.add_message(first)
    assert buffer.add_message(second) == NEW


ACCEPTED = "How did the therapist respond to distress?"
REFUSED = "How did the therapist respond to distress early?"
EXPANDED = "How did the therapist respond to distress early and late?"


def test_expanded_question_is_compared_with_the_last_accepted_one():
    buffer = MessageBuffer()
    assert buffer.add_message(ACCEPTED) == NEW
    assert buffer.add_message(REFUSED) == NEAR_REPEAT
    assert buffer.add_message(EXPANDED) == NEW


def test_refused_question_is_not_reported_as_already_asked():
    buffer = MessageBuffer()
    buffer.add_message(ACCEPTED)
    buffer.add_message(REFUSED)
    assert buffer.add_message(REFUSED) == NEAR_REPEAT


def test_app_answers_the_same_question_about_another_line(make_app, fake_openai):
    at = make_app().run()
    at.chat_input[0].set_value("What did the therapist do in line 3?").run()
    at.chat_input[0].set_value("What did the therapist do in line 7?").run()
    assert not at.exception
    assert not at.info
    assert len(fake_openai.requests) == 2
    assert fake_openai.requests[-1]["messages"][-1] == {
        "role": "user",
        "content": "What did the therapist do in line 7?",
    }
