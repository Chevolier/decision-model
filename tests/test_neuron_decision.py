"""The host-side letter readout of the Trainium deployment (neuron/decision_neuron.py).

No Neuron hardware or model weights needed; the swift comparison runs when torch and ms-swift (scripts/fetch_ms_swift.sh) import.
"""
import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "neuron"))

from decision_neuron import SEMIF_SYSTEM, LetterHead, chat_messages, decide_from_logprobs  # noqa: E402


class LetterTokenizer:
    """A letter is one token with id 1000 + its index."""

    def encode(self, text, add_special_tokens=False):
        return [1000 + ord(text) - ord("A")] if len(text) == 1 else [1, 2]


def test_zero_shot_head_layout():
    head = LetterHead.zero_shot(LetterTokenizer())
    assert len(head.verbalizer_ids) == 54
    assert head.letter_ids("noul", 2) == [1000, 1001]
    assert head.letter_ids("score", 5) == [1000 + i for i in range(5)]
    assert head.letter_ids("choice", 26)[-1] == 1025
    with pytest.raises(ValueError):
        head.letter_ids("noul", 3)


def test_probabilities_match_letter_head_formula():
    head = LetterHead.zero_shot(LetterTokenizer())
    head.bias[28:31] = [0.5, -0.2, 0.0]  # choice A..C
    head.temperatures["choice"] = 1.3
    head.head_temperature = 1.1
    lps = [-0.4, -1.5, -3.0]
    z = [(lp + b) / (1.1 * 1.3) for lp, b in zip(lps, [0.5, -0.2, 0.0])]
    ref = [math.exp(v) / sum(math.exp(u) for u in z) for v in z]
    assert head.probabilities("choice", lps) == pytest.approx(ref)


def test_missing_letters_get_the_floor():
    head = LetterHead.zero_shot(LetterTokenizer())
    top = {1000: -0.1, 1001: -2.5, 7: -9.0}  # C (1002) not in the top k
    d = decide_from_logprobs(head, "choice", 3, top)
    assert d.missing == 1
    assert d.letter_logprobs == [-0.1, -2.5, -9.0]
    assert sum(d.probs) == pytest.approx(1.0)


def test_from_json_reads_scoring_head(tmp_path):
    meta = {"bias": [0.1] * 54, "verbalizer_ids": list(range(54)),
            "ranges": {"noul": [0, 2], "score": [2, 28], "choice": [28, 54]},
            "head_temperature": 1.0, "temperatures": {"noul": 0.9, "choice": 1.2, "score": 1.05}}
    p = tmp_path / "scoring_head.json"
    p.write_text(json.dumps(meta))
    head = LetterHead.from_json(p)
    assert head.temperatures == {"noul": 0.9, "choice": 1.2, "score": 1.05}
    assert head.letter_ids("score", 3) == [2, 3, 4]
    p.write_text(json.dumps({**meta, "head_type": "pointer"}))
    with pytest.raises(ValueError):
        LetterHead.from_json(p)


def test_prompt_matches_ms_swift_chat_template():
    """The system message and JSON payload are those of ms-swift's GenericDecisionChatTemplate."""
    path = Path(__file__).resolve().parents[1] / "ms-swift/swift/template/templates/decision.py"
    if not path.exists():
        pytest.skip("ms-swift not fetched (scripts/fetch_ms_swift.sh)")
    src = path.read_text()
    assert repr(SEMIF_SYSTEM)[1:-1] in src.replace("'\n                 '", "")
    msgs = chat_messages("state", "q?", ["x", "y"])
    assert msgs[0] == {"role": "system", "content": SEMIF_SYSTEM}
    assert json.loads(msgs[1]["content"]) == {
        "evidence": "state", "criterion": "q?",
        "options": [{"letter": "A", "description": "x"}, {"letter": "B", "description": "y"}]}


def test_merge_lora_matches_closed_form(tmp_path):
    torch = pytest.importorskip("torch")
    st = pytest.importorskip("safetensors.torch")
    from merge_lora import merge

    base, adapter, out = tmp_path / "base", tmp_path / "adapter", tmp_path / "out"
    base.mkdir()
    adapter.mkdir()
    g = torch.Generator().manual_seed(0)
    q = torch.randn(8, 6, generator=g).to(torch.bfloat16)
    norm = torch.ones(6, dtype=torch.bfloat16)
    st.save_file({"model.language_model.layers.0.self_attn.q_proj.weight": q}, str(base / "a.safetensors"))
    st.save_file({"model.language_model.norm.weight": norm}, str(base / "b.safetensors"))
    (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
        "model.language_model.layers.0.self_attn.q_proj.weight": "a.safetensors",
        "model.language_model.norm.weight": "b.safetensors"}}))
    (base / "config.json").write_text("{}")
    A, B = torch.randn(2, 6, generator=g), torch.randn(8, 2, generator=g)
    prefix = "base_model.model.model.model.language_model.layers.0.self_attn.q_proj"  # peft + a wrapper module
    st.save_file({f"{prefix}.lora_A.weight": A, f"{prefix}.lora_B.weight": B}, str(adapter / "adapter_model.safetensors"))
    (adapter / "adapter_config.json").write_text(json.dumps({"r": 2, "lora_alpha": 4}))
    (adapter / "scoring_head.json").write_text("{}")
    st.save_file({"bias": torch.zeros(4)}, str(adapter / "scoring_head.safetensors"))

    info = merge(base, adapter, out)
    assert info["merged_weights"] == 1 and info["scale"] == 2.0
    merged = st.load_file(str(out / "model.safetensors"))
    expected = (q.float() + 2.0 * (B @ A)).to(torch.bfloat16)
    assert torch.equal(merged["model.language_model.layers.0.self_attn.q_proj.weight"], expected)
    assert torch.equal(merged["model.language_model.norm.weight"], norm)
    assert (out / "config.json").exists() and (out / "scoring_head.json").exists()
    # vLLM loads every *.safetensors of a single-file model: only model weights may be there
    assert sorted(f.name for f in out.glob("*.safetensors")) == ["model.safetensors"]


def test_merge_lora_maps_text_model_keys_to_multimodal_checkpoint():
    # Qwen3.5: ms-swift trains the text model (`model.layers.*`); the checkpoint stores `model.language_model.layers.*`
    # and an MTP tower `mtp.layers.*` whose suffixes collide with the decoder's.
    from merge_lora import base_weight_key

    base = {"model.language_model.layers.0.mlp.down_proj.weight", "mtp.layers.0.mlp.down_proj.weight",
            "model.language_model.layers.0.linear_attn.in_proj_a.weight"}
    assert base_weight_key("base_model.model.model.layers.0.mlp.down_proj.lora_A.weight", base) \
        == "model.language_model.layers.0.mlp.down_proj.weight"
    assert base_weight_key("base_model.model.model.layers.0.linear_attn.in_proj_a.lora_B.weight", base) \
        == "model.language_model.layers.0.linear_attn.in_proj_a.weight"
    # Gemma 4: the adapter already names the multimodal path
    assert base_weight_key("base_model.model.model.language_model.layers.0.mlp.down_proj.lora_A.weight", base) \
        == "model.language_model.layers.0.mlp.down_proj.weight"
    with pytest.raises(KeyError):
        base_weight_key("base_model.model.model.layers.9.mlp.up_proj.lora_A.weight", base)
