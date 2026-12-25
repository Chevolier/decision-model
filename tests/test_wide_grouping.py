"""Jeff-style grouped answering of wide questions in scripts/predict_decision_sets.py (no model needed)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from predict_decision_sets import infer_wide, split_groups  # noqa: E402


class FakeEngine:
    """Answers each request with probabilities proportional to the option's weight (its text is a number)."""
    def infer(self, inputs, request_config, use_tqdm=False):
        class R:
            def __init__(self, probs):
                self.choices = [type("C", (), {"message": type("M", (), {"content": [{"probs": probs}]})()})()]
        out = []
        for inp in inputs:
            w = [float(o) for o in inp["options"][0]]
            out.append(R([x / sum(w) for x in w]))
        return out


def test_split_groups():
    assert [len(g) for g in split_groups(17, 16)] == [8, 9]
    assert [len(g) for g in split_groups(26, 16)] == [13, 13]
    assert split_groups(5, 16) == [list(range(5))]


def test_infer_wide_matches_direct_for_narrow_and_combines_wide():
    narrow = {"options": [["1", "2", "3"]]}
    wide = {"options": [[str(i + 1) for i in range(20)]]}
    direct = infer_wide(FakeEngine(), None, [narrow, wide], None)
    grouped = infer_wide(FakeEngine(), None, [narrow, wide], 16)
    assert grouped[0] == direct[0]
    assert abs(sum(grouped[1]) - 1) < 1e-9 and len(grouped[1]) == 20
    assert max(range(20), key=grouped[1].__getitem__) == 19      # the heaviest option still wins
