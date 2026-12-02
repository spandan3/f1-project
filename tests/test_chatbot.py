"""Rule-based chatbot answers, checked against the bundled database (no LLM needed)."""

import pytest

from backend.chatbot import ask_question
from backend.chatbot.rule_handlers import extract_driver, extract_position, extract_year_and_race


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        (
            "Who won the Bahrain Grand Prix in 2024?",
            "VER (Red Bull Racing) won at the 2024 Bahrain Grand Prix.",
        ),
        ("Who finished 2nd in Monaco 2024?", "PIA (McLaren) finished 2nd at the 2024 Monaco Grand Prix."),
        ("How many podiums did Verstappen get in 2024?", "VER scored 14 podiums, including 9 wins."),
        (
            "Who got pole position at Silverstone 2022?",
            "SAI (Ferrari) took pole position at the 2022 British Grand Prix.",
        ),
        ("Who won most races in 2023?", "VER won 19 races."),
    ],
)
def test_rule_based_answers(question, expected):
    response = ask_question(question, use_llm=False)
    assert response["method"] == "rule_based"
    assert response["answer"] == expected


def test_fastest_lap_is_formatted_as_lap_time():
    answer = ask_question("Who had the fastest lap in Monaco 2023?", use_llm=False)["answer"]
    assert answer.endswith("1:15.650.")


def test_unknown_question_without_llm_explains_what_is_supported():
    response = ask_question("What is the meaning of life?", use_llm=False)
    assert response["method"] == "none"
    assert "examples" in response["answer"]


def test_extractors():
    assert extract_year_and_race("Who won at Interlagos in 2023?") == (2023, "São Paulo Grand Prix")
    assert extract_year_and_race("abu dhabi 2021") == (2021, "Abu Dhabi Grand Prix")
    assert extract_driver("How many wins did Hamilton get?") == "HAM"
    assert extract_driver("Checo podiums") == "PER"
    assert extract_position("who finished P5") == 5
    assert extract_position("who came third") == 3
