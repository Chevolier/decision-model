"""ms-swift external plugin: register the converted training data as decision datasets.

    swift sft --external_plugins scripts/swift_decider_plugin.py --dataset decider_train --val_dataset decider_val ...

Registers, from $DECIDER_SWIFT_DATA (default data/jeff_swift, written by scripts/jeff_to_swift.py; the names are
historical):
  decider_train    train.jsonl
  decider_val      val.jsonl     (validation loss and the post-training temperature fit)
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
_DATA = Path(os.environ.get("DECIDER_SWIFT_DATA", _REPO / "data" / "jeff_swift"))
_OPENDECISIONS = Path(os.environ.get("OPENDECISIONS_SWIFT", _REPO / "data" / "OpenDecisions" / "swift.jsonl"))

for name, path in (("decider_train", _DATA / "train.jsonl"), ("decider_val", _DATA / "val.jsonl"),
                   ("opendecisions", _OPENDECISIONS)):
    register_dataset(DatasetMeta(dataset_name=name, dataset_path=str(path),
                                 preprocess_func=GenericDecisionPreprocessor()), exist_ok=True)
