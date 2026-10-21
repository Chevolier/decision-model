import pytest

from decision_model import prompt as P

CHOICE = {"type": "choice", "instructions": "What does the customer want?",
          "criteria": {"cancel": "close the card", "limit": "change the limit", "other": None}}
SCORE = {"type": "score", "instructions": "How upset is the customer?", "criteria": ["calm", "annoyed", "angry"]}
NOUL = {"type": "noul", "instructions": "The request is urgent."}


def user_text(messages):
    return messages[-1]["content"]


def test_parse_keys_and_fallbacks():
    d = P.parse_question(CHOICE)
    assert d.labels == ("cancel", "limit", "other") and d.texts == ("close the card", "change the limit", None)
    assert P.option_texts(d) == ["close the card", "change the limit", "other"]
    assert P.parse_question(SCORE).labels == ("0", "1", "2")
    noul = P.parse_question(NOUL)
    assert noul.labels == ("true", "false") and P.option_texts(noul) == ["true", "false"]
    assert P.parse_question({**CHOICE, "criteria": ["a", "b"]}).texts == (None, None)
    assert P.describe({"x": 1}) == '{"x": 1}' and P.describe("") is None


def test_quyet_v1_layout():
    messages = P.quyet_messages("Please close my card.", P.parse_question(CHOICE), version=1)
    assert messages[0] == {"role": "system", "content": P.QUYET_SYSTEM}
    assert user_text(messages) == ("State:\nPlease close my card.\n\nQuestion: What does the customer want?\n"
                                   "Choose the option that fits best.\n\nOptions:\nA. close the card\n"
                                   "B. change the limit\nC. other\n\nAnswer with one letter.")


def test_quyet_v2_layout_and_hints():
    messages = P.quyet_messages("s", P.parse_question(SCORE), version=2)
    assert len(messages) == 1 and messages[0]["role"] == "user"
    assert user_text(messages).endswith("(levels are ordered from lowest to highest).\n\nOptions:\nA. calm\nB. annoyed\nC. angry")
    noul = user_text(P.quyet_messages("s", P.parse_question(NOUL), version=2))
    assert "Choose A if the statement is true for this state, B if it is not.\n\nOptions:\nA. true\nB. false" in noul


def test_state_serialization():
    state = {"message": "hi", "n": [1, 2]}
    assert P.serialize_state(state) == '{\n "message": "hi",\n "n": [\n  1,\n  2\n ]\n}'
    assert P.serialize_state(state, compact=True) == '{"message":"hi","n":[1,2]}'
    assert P.serialize_state("text") == "text"


def test_semif_layout():
    messages = P.semif_messages({"message": "hi"}, P.parse_question({**NOUL, "criteria": {"true": "urgent"}}))
    assert messages[0]["content"] == P.SEMIF_SYSTEM
    assert user_text(messages) == ('{"evidence": {"message": "hi"}, "criterion": "The request is urgent.", "options": '
                                   '[{"letter": "A", "description": "true: urgent"}, '
                                   '{"letter": "B", "description": "false: The proposition is false."}]}')


@pytest.mark.parametrize("question", [
    {"type": "rank", "instructions": "x", "criteria": ["a", "b"]},
    {"type": "choice", "instructions": " ", "criteria": ["a", "b"]},
    {"type": "choice", "instructions": "x", "criteria": ["a"]},
    {"type": "choice", "instructions": "x", "criteria": [str(i) for i in range(17)]},
    {"type": "score", "instructions": "x", "criteria": {"a": 1}},
])
def test_rejects_malformed(question):
    with pytest.raises(P.PromptError):
        P.parse_question(question)


def test_temperature_lookup():
    temps = {"choice": 1.3, "choice:6-10": 1.5}
    assert P.temperature(temps, "choice", 4) == 1.3 and P.temperature(temps, "choice", 7) == 1.5
    assert P.temperature(temps, "noul", 2) == 1.0
