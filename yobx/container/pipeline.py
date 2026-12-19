"""
Saves generation models as :class:`onnx_light.onnx.PipelineProto`.

A pipeline bundles the ONNX model run by the generation loop with its tensor
interface names, its generation settings and the configuration files of the
original model stored in ``metadata_props``. onnx-light loads it with
``onnx_light.onnx.load`` and executes it with ``LoadedRuntimePipeline``.
"""

import dataclasses
import json
import os
from typing import Dict, List, Optional

from onnx_light import onnx

#: Extensions ``onnx_light.onnx.load`` reads as a :class:`onnx_light.onnx.PipelineProto`.
PIPELINE_EXTENSIONS = (".pipeline", ".pipe-onnx")

#: Configuration files stored in the metadata of a pipeline and copied next to it.
CONFIG_FILES = ("config.json", "generation_config.json")

# Settings of a pipeline compared with the ones of the rebuilt pipeline in
# GenerationPipeline.from_proto.
_PIPELINE_SETTINGS = (
    "embedding",
    "decode",
    "input_ids_name",
    "logits_name",
    "attention_mask_name",
    "position_ids_name",
    "max_new_tokens",
    "temperature",
    "top_k",
    "top_p",
    "seed",
    "domain",
    "doc_string",
    "producer_name",
    "producer_version",
    "pipeline_version",
)

# Keys ignored when an existing configuration file is compared with the stored one.
_IGNORED_CONFIG_KEYS = {"transformers_version"}


def check_pipeline_filename(file_path: str) -> None:
    """Raises an exception if *file_path* cannot be loaded as a pipeline."""
    if not os.fspath(file_path).endswith(PIPELINE_EXTENSIONS):
        raise ValueError(
            f"A generation model is saved as a PipelineProto, the file name must end with "
            f"{' or '.join(PIPELINE_EXTENSIONS)}, not {os.fspath(file_path)!r}."
        )


@dataclasses.dataclass
class GenerationPipeline:
    """
    Describes the :class:`onnx_light.onnx.PipelineProto` wrapping a generation model.

    :param configs: configuration files of the original model, the file name
        (such as ``"config.json"`` or ``"generation_config.json"``) mapped to its
        JSON content, stored in ``metadata_props`` under the file name
    :param eos_token_ids: tokens ending the generation
    :param pad_token_id: token appended to finished rows, None for the default
    :param name: pipeline name
    :param metadata: other ``metadata_props``, stored in the pipeline only
    """

    configs: Dict[str, str] = dataclasses.field(default_factory=dict)
    eos_token_ids: List[int] = dataclasses.field(default_factory=list)
    pad_token_id: Optional[int] = None
    name: str = ""
    metadata: Dict[str, str] = dataclasses.field(default_factory=dict)

    def make_proto(self, prefill: onnx.ModelProto) -> onnx.PipelineProto:
        """Returns the pipeline running *prefill* for every generation step."""
        inputs = {str(i.name) for i in prefill.graph.input}
        pipeline = onnx.PipelineProto(prefill=prefill, input_ids_name="input_ids")
        if self.name:
            pipeline.name = self.name
        outputs = {str(o.name) for o in prefill.graph.output}
        if "logits" in outputs:
            pipeline.logits_name = "logits"
        if "attention_mask" in inputs:
            pipeline.attention_mask_name = "attention_mask"
        if "position_ids" in inputs:
            pipeline.position_ids_name = "position_ids"
        if self.eos_token_ids:
            pipeline.eos_token_ids.extend(self.eos_token_ids)
        if self.pad_token_id is not None:
            pipeline.pad_token_id = self.pad_token_id
        for key, value in {**self.configs, **self.metadata}.items():
            pipeline.metadata_props.add(key=key, value=value)
        return pipeline

    def _config_path(self, folder: str, name: str) -> str:
        if name not in CONFIG_FILES:
            raise ValueError(f"Unexpected configuration file {name!r}, expected {CONFIG_FILES}.")
        return os.path.join(folder, name)

    def check_configs(self, folder: str) -> None:
        """Raises an exception if a configuration file in *folder* differs from the stored one."""
        for name, content in self.configs.items():
            path = self._config_path(folder, name)
            if not os.path.exists(path):
                continue
            with open(path, encoding="utf-8") as stream:
                existing = json.load(stream)
            expected = json.loads(content)
            for key in _IGNORED_CONFIG_KEYS:
                existing.pop(key, None)
                expected.pop(key, None)
            if existing != expected:
                raise ValueError(
                    f"{path!r} already exists and differs from the configuration of the "
                    f"exported model, it is not overwritten."
                )

    def write_configs(self, folder: str) -> None:
        """Writes every configuration file missing from *folder*, see :meth:`check_configs`."""
        for name, content in self.configs.items():
            path = self._config_path(folder, name)
            if not os.path.exists(path):
                with open(path, "w", encoding="utf-8") as stream:
                    stream.write(content)

    def save(self, prefill: onnx.ModelProto, file_path: str) -> onnx.PipelineProto:
        """
        Saves the pipeline running *prefill* into *file_path* and copies the
        configuration files next to it unless they already exist.
        External weights of *prefill* must be relative to the directory of *file_path*.
        """
        check_pipeline_filename(file_path)
        folder = os.path.dirname(os.path.abspath(file_path))
        self.check_configs(folder)
        pipeline = self.make_proto(prefill)
        onnx.save(pipeline, file_path)
        self.write_configs(folder)
        return pipeline

    @classmethod
    def from_proto(cls, pipeline: onnx.PipelineProto) -> "GenerationPipeline":
        """
        Restores the description stored in *pipeline*.

        :raises ValueError: if :meth:`make_proto` cannot rebuild the same
            pipeline, for example if it has other stages than ``prefill`` or
            other tensor names
        """
        props = [(str(p.key), str(p.value)) for p in pipeline.metadata_props]
        result = cls(
            configs={k: v for k, v in props if k in CONFIG_FILES},
            eos_token_ids=[int(t) for t in pipeline.eos_token_ids],
            pad_token_id=(
                int(pipeline.pad_token_id) if pipeline.HasField("pad_token_id") else None
            ),
            name=str(pipeline.name) if pipeline.HasField("name") else "",
            metadata={k: v for k, v in props if k not in CONFIG_FILES},
        )
        rebuilt = result.make_proto(pipeline.prefill)
        different = [
            field
            for field in _PIPELINE_SETTINGS
            if pipeline.HasField(field) != rebuilt.HasField(field)
            or (pipeline.HasField(field) and getattr(pipeline, field) != getattr(rebuilt, field))
        ]
        if different:
            raise ValueError(
                f"Only a pipeline running its prefill stage with the default settings "
                f"is supported, these fields differ: {different}."
            )
        return result


def make_generation_pipeline(config, generation_config=None) -> GenerationPipeline:
    """
    Returns the :class:`GenerationPipeline` of a Transformers model.

    :param config: :class:`transformers.PretrainedConfig`, stored as ``config.json``
    :param generation_config: :class:`transformers.GenerationConfig`, stored as
        ``generation_config.json``, it gives the end-of-sequence and padding tokens
    """
    configs = {"config.json": config.to_json_string()}
    source = config
    if generation_config is not None:
        configs["generation_config.json"] = generation_config.to_json_string()
        source = generation_config
    eos = getattr(source, "eos_token_id", None)
    if eos is None and source is not config:
        eos = getattr(config, "eos_token_id", None)
    pad = getattr(source, "pad_token_id", None)
    return GenerationPipeline(
        configs=configs,
        eos_token_ids=(
            []
            if eos is None
            else [int(t) for t in (eos if isinstance(eos, (list, tuple)) else [eos])]
        ),
        pad_token_id=None if pad is None else int(pad),
        name=str(getattr(config, "_name_or_path", "") or ""),
    )


def load_pipeline_stage(file_path: str, stage: str = "prefill") -> onnx.ModelProto:
    """
    Loads *stage* (``"embedding"``, ``"prefill"`` or ``"decode"``) of the pipeline saved
    in *file_path* with its external weights, onnx-light cannot load them from the
    pipeline itself (xadupre/onnx-light#6244).
    """
    import tempfile

    pipeline = onnx.load(os.fspath(file_path), load_external_data=False)
    if not isinstance(pipeline, onnx.PipelineProto):
        raise TypeError(f"{os.fspath(file_path)!r} is not a PipelineProto.")
    if not pipeline.HasField(stage):
        raise ValueError(f"The pipeline has no stage {stage!r}.")
    # External locations are relative to the pipeline directory.
    folder = os.path.dirname(os.path.abspath(file_path))
    handle, path = tempfile.mkstemp(suffix=".onnx", dir=folder)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(getattr(pipeline, stage).SerializeToString())
        return onnx.load(path, load_external_data=True)
    finally:
        os.remove(path)
