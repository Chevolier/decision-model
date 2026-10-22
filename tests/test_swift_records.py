import random
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "decider"))

from decision_records.swift_records import (  # noqa: E402
    convert_question, decider_example_to_record, infer_kind, jev_item_to_record)


def test_infer_kind():
    assert infer_kind(["no", "yes"]) == "noul"
    assert infer_kind(["yes: urgent", "no: not urgent"]) == "noul"
    assert infer_kind(["false", "true"]) == "noul"
    assert infer_kind(["0: calm", "1: annoyed", "2: angry"]) == "score"
    assert infer_kind(["2: b", "1: a"]) == "choice"                      # levels must ascend
    assert infer_kind(["positive", "negative", "neutral"]) == "choice"
    assert infer_kind(["yes", "maybe"]) == "choice"


def test_noul_is_false_first_and_gold_follows():
    q = convert_question("Urgent?", ["yes", "no"], 0, random.Random(0))
    assert q == {"kind": "noul", "question": "Urgent?", "options": ["no", "yes"], "gold": 1}


def test_score_keeps_order():
    q = convert_question("Mood?", ["0: calm", "1: annoyed", "2: angry"], 2, random.Random(0))
    assert q["kind"] == "score" and q["options"] == ["0: calm", "1: annoyed", "2: angry"] and q["gold"] == 2


def test_choice_shuffles_and_tracks_gold():
    options = [f"label {i}" for i in range(6)]
    q = convert_question("Which?", options, 4, random.Random(1))
    assert sorted(q["options"]) == sorted(options) and q["options"][q["gold"]] == "label 4"


def test_wide_choice_is_subsampled_to_26_keeping_gold_and_abstain():
    options = [f"intent {i}" for i in range(150)] + ["none of the above"]
    q = convert_question("Intent?", options, 97, random.Random(0))
    assert len(q["options"]) == 26
    assert q["options"][q["gold"]] == "intent 97" and "none of the above" in q["options"]


def test_unusable_questions_are_dropped():
    assert convert_question("?", ["a", "b"], -1, random.Random(0)) is None
    assert convert_question("?", [f"{i}: level" for i in range(30)], 3, random.Random(0)) is None
    example = SimpleNamespace(task="t", context="ctx", qs=[SimpleNamespace(text="?", options=["a", "b"], gold=-1)])
    assert decider_example_to_record(example, random.Random(0), 0) is None


def test_example_keeps_all_questions():
    example = SimpleNamespace(task="banking77", context="I lost my card", qs=[
        SimpleNamespace(text="Intent?", options=["lost card", "top up"], gold=0),
        SimpleNamespace(text="Urgent?", options=["no", "yes"], gold=1)])
    record = decider_example_to_record(example, random.Random(0), 7)
    assert record["id"] == "banking77-7" and record["state"] == "I lost my card"
    assert [q["kind"] for q in record["questions"]] == ["choice", "noul"]


def test_jev_items_use_deciders_mapping():
    choice = {"id": "c", "family": "usecase", "state": {"note": "double the order"}, "expected": "higher",
              "question": {"type": "choice", "instructions": "Volume?",
                           "criteria": {"lower": "Orders less.", "higher": "Orders more."}}}
    record, keys = jev_item_to_record(choice)
    q = record["questions"][0]
    assert keys == ["lower", "higher"] and q["options"] == ["lower: Orders less.", "higher: Orders more."]
    assert q["kind"] == "choice" and q["gold"] == 1 and record["state"] == '{"note": "double the order"}'

    noul = {"id": "n", "state": "s", "expected": "yes",
            "question": {"type": "noul", "instructions": "Urgent?", "criteria": {"true": "Urgent.", "false": "Not."}}}
    record, keys = jev_item_to_record(noul)
    assert keys == ["false", "true"] and record["questions"][0]["options"] == ["no: Not.", "yes: Urgent."]
    assert record["questions"][0]["gold"] == 1

    score = {"id": "s", "state": "s", "expected": "2",
             "question": {"type": "score", "instructions": "How hard?", "criteria": ["easy", "medium", "hard"]}}
    record, keys = jev_item_to_record(score)
    assert keys == ["0", "1", "2"] and record["questions"][0]["options"] == ["0: easy", "1: medium", "2: hard"]
    assert record["questions"][0]["kind"] == "score" and record["questions"][0]["gold"] == 2
