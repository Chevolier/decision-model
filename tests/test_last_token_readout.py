"""The letter head's last-token path (lm_head only at the readout positions) against the full-sequence path.

Needs torch, transformers and ms-swift (scripts/fetch_ms_swift.sh) on the path, e.g. in the image:
    docker run --rm -v $PWD:$PWD -w $PWD -e PYTHONPATH=$PWD/ms-swift decision-model:latest python -m pytest -q tests
"""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("swift")

from swift.model.decision_head import JevVerbalizerHead  # noqa: E402
from swift.model.models.decision import ScoringModelLoader  # noqa: E402

VOCAB = 64


def tiny_llama():
    config = transformers.LlamaConfig(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2)
    return transformers.LlamaForCausalLM(config)


def tiny_gemma2():                                      # final logit softcapping, applied after lm_head
    config = transformers.Gemma2Config(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                       num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                                       final_logit_softcapping=0.5)
    return transformers.Gemma2ForCausalLM(config)


class IgnoresLogitsToKeep(transformers.LlamaForCausalLM):
    def forward(self, *args, logits_to_keep=0, **kwargs):
        return super().forward(*args, **kwargs)


def tiny_ignoring():
    return IgnoresLogitsToKeep(tiny_llama().config)


def attach_head(model):
    letters = list(range(10, 36))                       # 26 "letter" token ids
    head = JevVerbalizerHead(bias=[0.1 * i for i in range(54)], verbalizer_ids=letters[:2] + letters + letters,
                             ranges={'noul': (0, 2), 'score': (2, 28), 'choice': (28, 54)},
                             temperatures={'noul': 1.0, 'choice': 1.3, 'score': 0.8})
    ScoringModelLoader.__new__(ScoringModelLoader).attach_scoring_head(model, head)
    return head


def batch(left_padding):
    torch.manual_seed(0)
    lengths = [7, 4, 7, 2]                              # rows 0 and 2 share a readout position
    width = max(lengths)
    input_ids = torch.zeros(len(lengths), width, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    for r, n in enumerate(lengths):
        span = slice(width - n, width) if left_padding else slice(0, n)
        input_ids[r, span] = torch.randint(1, VOCAB, (n, ))
        attention_mask[r, span] = 1
    meta = {
        'record_index': [0, 1, 2, 3, 3],                # row 3 has two questions
        'n_options': [2, 5, 3, 26, 4],
        'kinds': [0, 1, 2, 2, 1],                       # QUESTION_TYPES: noul 0, choice 1, score 2
        'counts': [1, 1, 1, 2],
        'max_opt': 26,
        'left_padding': left_padding,
        'seq_lens': attention_mask.sum(dim=-1).tolist(),
    }
    return input_ids, attention_mask, meta


@pytest.mark.parametrize("build", [tiny_llama, tiny_gemma2, tiny_ignoring])
@pytest.mark.parametrize("left_padding", [False, True])
def test_last_token_matches_full_sequence(build, left_padding):
    torch.manual_seed(1)
    model = build().float()
    head = attach_head(model)
    input_ids, attention_mask, meta = batch(left_padding)

    new = model(input_ids=input_ids, attention_mask=attention_mask, decision_meta=dict(meta))
    head.reads_last_token = False                       # the original path: full-sequence logits
    old = model(input_ids=input_ids, attention_mask=attention_mask, decision_meta=dict(meta))

    assert torch.equal(new.option_mask, old.option_mask)
    real = new.option_mask
    torch.testing.assert_close(new.logits[real], old.logits[real], rtol=1e-5, atol=1e-5)
    assert torch.equal(new.kinds, old.kinds)


def test_last_token_backward():
    model = tiny_gemma2().float()
    attach_head(model)
    input_ids, attention_mask, meta = batch(False)
    out = model(input_ids=input_ids, attention_mask=attention_mask, decision_meta=meta)
    out.logits[out.option_mask].sum().backward()
    assert model.model.layers[0].self_attn.q_proj.weight.grad is not None
