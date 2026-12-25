"""The alternative generic_decision heads (SWIFT_DECISION_HEAD): Jeff's residual head and strands-decider's pointer head.

Needs torch, transformers and ms-swift (scripts/fetch_ms_swift.sh) on the path, e.g. in the image:
    docker run --rm -v $PWD:$PWD -w $PWD -e PYTHONPATH=$PWD/ms-swift decision-model:heads python -m pytest -q tests
"""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("swift")

from swift.model.decision_head import JeffResidualHead, PointerOptionHead  # noqa: E402
from test_last_token_readout import VOCAB, attach_head, batch, tiny_gemma2, tiny_llama  # noqa: E402
from swift.model.models.decision import ScoringModelLoader  # noqa: E402

LETTERS = list(range(10, 36))


def attach(model, head):
    ScoringModelLoader.__new__(ScoringModelLoader).attach_scoring_head(model, head)
    return head


def option_spans(meta, attention_mask):
    """Option end positions inside each row's unpadded sequence (any distinct positions before its last token)."""
    spans = []
    for ri, n in zip(meta['record_index'], meta['n_options']):
        length = int(attention_mask[ri].sum())
        spans.append([(p, p + 1) for p in [(j % max(1, length - 1)) for j in range(n)]])
    return spans


@pytest.mark.parametrize("build", [tiny_llama, tiny_gemma2])
@pytest.mark.parametrize("left_padding", [False, True])
def test_jeff_head_starts_at_the_letter_readout(build, left_padding):
    torch.manual_seed(1)
    model = build().float()
    letter = attach_head(model)
    input_ids, attention_mask, meta = batch(left_padding)
    letter.bias.data.zero_()
    letter.temperatures.fill_(1.0)
    ref = model(input_ids=input_ids, attention_mask=attention_mask, decision_meta=dict(meta))

    torch.manual_seed(1)
    model = build().float()
    attach(model, JeffResidualHead(32, LETTERS, stats_batches=1))
    out = model(input_ids=input_ids, attention_mask=attention_mask, decision_meta=dict(meta))
    real = ref.option_mask
    assert torch.equal(out.option_mask, real)
    # softmax over the options: the letter head reads log P(letter), Jeff's the letter logits (a shift per row)
    torch.testing.assert_close(torch.log_softmax(out.logits.masked_fill(~real, -1e9), -1)[real],
                               torch.log_softmax(ref.logits.masked_fill(~real, -1e9), -1)[real], rtol=1e-5, atol=1e-5)


def test_jeff_statistics_then_correction():
    torch.manual_seed(0)
    model = tiny_llama().float()
    jeff = attach(model, JeffResidualHead(32, LETTERS, stats_batches=2))
    model.train()
    input_ids, attention_mask, meta = batch(False)
    for _ in range(2):
        model(input_ids=input_ids, attention_mask=attention_mask, decision_meta=dict(meta))
    assert int(jeff.stats_seen) == 2 and jeff.sigma.min() > 0 and jeff.mu.abs().sum() > 0
    out = model(input_ids=input_ids, attention_mask=attention_mask, decision_meta=dict(meta))
    out.logits[out.option_mask].sum().backward()
    assert jeff.delta.weight.grad is not None and jeff.delta.weight.grad.abs().sum() > 0
    state = jeff.head_state_dict()
    assert {'delta.weight', 'delta.bias', 'mu', 'sigma', 'stats_seen'} <= set(state)


@pytest.mark.parametrize("left_padding", [False, True])
def test_pointer_head_left_and_right_padding_agree(left_padding):
    torch.manual_seed(2)
    model = tiny_llama().float()
    head = attach(model, PointerOptionHead(32, dim=8, dropout=0.0))
    model.eval()
    results = {}
    for lp in (False, True):
        input_ids, attention_mask, meta = batch(lp)
        meta['option_spans'] = option_spans(meta, attention_mask)
        results[lp] = model(input_ids=input_ids, attention_mask=attention_mask, decision_meta=meta)
    real = results[False].option_mask
    torch.testing.assert_close(results[True].logits[real], results[False].logits[real], rtol=1e-4, atol=1e-4)


def test_pointer_head_backward_and_mismatch():
    torch.manual_seed(3)
    model = tiny_gemma2().float()
    head = attach(model, PointerOptionHead(32, dim=8))
    input_ids, attention_mask, meta = batch(False)
    meta['option_spans'] = option_spans(meta, attention_mask)
    out = model(input_ids=input_ids, attention_mask=attention_mask, decision_meta=dict(meta))
    out.logits[out.option_mask].sum().backward()
    assert head.q.weight.grad is not None and model.model.layers[0].self_attn.q_proj.weight.grad is not None
    meta['option_spans'] = meta['option_spans'][:-1]
    with pytest.raises(ValueError):
        model(input_ids=input_ids, attention_mask=attention_mask, decision_meta=dict(meta))


def test_all_linear_skips_the_head():
    from swift.utils import find_all_linears
    model = tiny_llama().float()
    attach(model, PointerOptionHead(32, dim=8))
    model.model_meta = type('Meta', (), {'model_arch': None})()
    names = find_all_linears(model)
    assert 'q_proj' in names
    assert all('scoring_head' not in n for n in names)


def test_letter_head_without_bias():
    torch.manual_seed(4)
    model = tiny_llama().float()
    head = attach_head(model).without_bias()
    assert 'bias' not in dict(head.named_parameters()) and torch.equal(head.bias, torch.zeros(54))
    assert head.extra_state_for_save()['head_type'] == 'letter_nobias'
    input_ids, attention_mask, meta = batch(False)
    out = model(input_ids=input_ids, attention_mask=attention_mask, decision_meta=meta)
    out.logits[out.option_mask].sum().backward()
    assert head.bias.grad is None


def test_letter_head_with_16_slots():
    from swift.model.decision_head import JevVerbalizerHead

    class Tok:
        def encode(self, text, add_special_tokens=False):
            return [ord(text) - 55]          # 'A' -> 10, ..., 'P' -> 25
    head = JevVerbalizerHead.from_tokenizer(Tok(), n_letters=16)
    assert len(head.bias) == 2 + 16 + 16
    assert head.ranges.tolist() == [[0, 2], [18, 34], [2, 18]]   # noul, choice, score
    model = tiny_llama().float()
    attach(model, head)
    input_ids, attention_mask, meta = batch(False)
    meta['n_options'] = [2, 5, 3, 16, 4]
    meta['max_opt'] = 16
    out = model(input_ids=input_ids, attention_mask=attention_mask, decision_meta=dict(meta))
    assert out.logits.shape == (5, 16)
    meta['n_options'] = [2, 5, 3, 17, 4]
    with pytest.raises(ValueError):
        model(input_ids=input_ids, attention_mask=attention_mask, decision_meta=dict(meta))
