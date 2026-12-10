# The SageMaker image, for training jobs and endpoints: the training image of docker/Dockerfile
# (decision-model:latest) plus the dataset plugin, the record conversion (decision_records/, for Jev items), the
# training entry and the inference server. Build from the repository root
# (sagemaker/build_and_push.sh does both builds):
#
#   docker build -f docker/Dockerfile -t decision-model:latest ms-swift
#   docker build -f sagemaker/Dockerfile -t decision-model-sagemaker:latest .
ARG BASE=decision-model:latest
FROM ${BASE}
COPY decision_records /opt/decision-model/decision_records
COPY scripts/swift_decider_plugin.py scripts/predict_decision_sets.py /opt/decision-model/scripts/
COPY sagemaker/entry.sh sagemaker/train_entry.sh sagemaker/serve.py /opt/decision-model/sagemaker/
RUN chmod +x /opt/decision-model/sagemaker/*.sh \
 && cd /opt/decision-model && python -c "import sys; sys.path[:0] = ['.']; \
from decision_records.swift_records import jev_item_to_record; import decision_records.jev_mapping"
EXPOSE 8080
ENTRYPOINT ["/opt/decision-model/sagemaker/entry.sh"]
