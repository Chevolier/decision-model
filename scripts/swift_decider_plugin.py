"""ms-swift external plugin: register the converted decider data as decision datasets.

    swift sft --external_plugins scripts/swift_decider_plugin.py --dataset decider_train --val_dataset decider_val ...

Registers, from $DECIDER_SWIFT_DATA (default data/decider/swift, written by scripts/decider_to_swift.py):
  decider_train    train.jsonl
  decider_val      val.jsonl     (in-task eval splits: validation loss and the post-training temperature fit)
  decider_heldout  heldout.jsonl (held-out tasks)
and $OPENDECISIONS_SWIFT (default data/OpenDecisions/swift.jsonl, written by scripts/predict_swift_decision.py
--export) as opendecisions, for `swift infer --metric acc`.

Every dataset uses ms-swift's GenericDecisionPreprocessor: one row per question, the record's own option texts for
all kinds (the letter readout reads A, B, ... for noul, score and choice alike).
"""
import os
from pathlib import Path

from swift.dataset import DatasetMeta, register_dataset
from swift.dataset.preprocessor.decision import GenericDecisionPreprocessor

_REPO = Path(__file__).resolve().parents[1]
_DATA = Path(os.environ.get("DECIDER_SWIFT_DATA", _REPO / "data" / "decider" / "swift"))
_OPENDECISIONS = Path(os.environ.get("OPENDECISIONS_SWIFT", _REPO / "data" / "OpenDecisions" / "swift.jsonl"))

for name, path in (("decider_train", _DATA / "train.jsonl"), ("decider_val", _DATA / "val.jsonl"),
                   ("decider_heldout", _DATA / "heldout.jsonl"), ("opendecisions", _OPENDECISIONS)):
    register_dataset(DatasetMeta(dataset_name=name, dataset_path=str(path),
                                 preprocess_func=GenericDecisionPreprocessor()), exist_ok=True)
