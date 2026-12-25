"""ms-swift's temperature_calibration fit: the ordinal RPS objective for score questions.

Needs torch and ms-swift (scripts/fetch_ms_swift.sh) on the path (see tests/test_last_token_readout.py).
"""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("swift")

from swift.callbacks import temperature_calibration as tc  # noqa: E402


def test_rps_matches_worked_example():
    # 0-4 scale, gold 3, 0.2 on the gold level: 0.8 on the neighbour costs 0.16, 0.8 on the far end 0.48
    mask = torch.ones(1, 5, dtype=torch.bool)
    target = torch.tensor([[0., 0., 0., 1., 0.]])
    near = torch.tensor([[0., 0., .8, .2, 0.]])
    far = torch.tensor([[.8, 0., 0., .2, 0.]])
    assert tc._rps_score(near, target, mask) == pytest.approx(0.16)
    assert tc._rps_score(far, target, mask) == pytest.approx(0.48)
    assert tc._expected_level_error(near, target, mask) == pytest.approx(abs(2.2 - 3) / 4)


def test_rps_ignores_padding():
    target = torch.tensor([[0., 1., 0., 0.]])
    probs = torch.tensor([[.3, .5, .2, 0.]])
    padded = torch.tensor([[True, True, True, False]])
    assert tc._rps_score(probs, target, padded) == pytest.approx(tc._rps_score(probs[:, :3], target[:, :3],
                                                                                padded[:, :3]))


@pytest.mark.parametrize("loss", ["brier", "rps"])
def test_proper_objectives_recover_the_true_temperature(loss):
    gen = torch.Generator().manual_seed(0)
    true_t, n, k = 1.7, 4000, 6
    logits = torch.randn(n, k, generator=gen) * 3
    gold = torch.multinomial(torch.softmax(logits / true_t, dim=-1), 1, generator=gen).squeeze(1)
    target = torch.nn.functional.one_hot(gold, k).float()
    mask = torch.ones(n, k, dtype=torch.bool)
    fit = tc.TemperatureCalibrationCallback.__new__(tc.TemperatureCalibrationCallback)
    fit.loss_name, fit.score_loss_name, fit.min_items = "brier", loss, 10
    assert fit._fit_one_temperature(logits, target, mask, loss) == pytest.approx(true_t, rel=0.1)
