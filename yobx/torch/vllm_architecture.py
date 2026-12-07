"""Describes the model executed by a single-rank eager vLLM engine."""

import os
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    import torch


def _install_observer(model, *, output: str, forward_index: int) -> None:
    """Installs capture inside the worker which owns the actual vLLM model."""
    from ._architecture_execution import ArchitectureObserver

    if hasattr(model, "_yobx_architecture_observer"):
        raise RuntimeError("An architecture observer is already installed on this model.")
    observer = ArchitectureObserver(model, output=output, forward_index=forward_index)
    observer.metadata = {
        "backend": "vllm",
        "phase": "decode" if forward_index else "prefill",
        "enforce_eager": True,
        "compilation_mode": 0,
        "load_format": "dummy",
    }
    model._yobx_architecture_observer = observer
    observer.__enter__()


def _remove_observer(model) -> bool:
    """Removes worker instrumentation and reports whether a forward was saved."""
    observer = model._yobx_architecture_observer
    try:
        observer.close()
        return observer.artifact is not None
    finally:
        del model._yobx_architecture_observer


class ArchitectureWorkerExtension:
    """Adds named RPCs without enabling vLLM's pickle-based serialization."""

    if TYPE_CHECKING:
        get_model: Callable[[], torch.nn.Module]

    def yobx_install_architecture(self, output: str, forward_index: int) -> None:
        """Installs the observer on the worker's actual model."""
        _install_observer(self.get_model(), output=output, forward_index=forward_index)

    def yobx_remove_architecture(self) -> bool:
        """Removes the observer and reports whether the export was saved."""
        return _remove_observer(self.get_model())


def export_vllm_architecture(
    model: str,
    output: str,
    *,
    sequence_length: int = 3,
    past_length: int = 0,
    dtype: str = "auto",
    attention_backend: str | None = None,
    gpu_memory_utilization: float = 0.5,
    kv_cache_memory_bytes: int = 64 * 1024 * 1024,
) -> dict[str, Any]:
    """Exports a real vLLM prefill or decode invocation as descriptive ONNX.

    Initializes dummy weights, without downloading a checkpoint or tokenizer.
    Generation still executes the real model, attention backend and custom
    kernels. Compilation and CUDA graphs are disabled so Python module scopes
    and dispatcher calls remain observable. The export describes this eager
    configuration, not kernels introduced by Inductor or CUDA graph replay.

    Args:
        model: Hugging Face model ID or local configuration directory.
        output: ONNX destination, visible from the vLLM worker.
        sequence_length: Number of prefill tokens, or one for decode.
        past_length: Prefill length before capturing the first decode step.
        dtype: Model dtype accepted by vLLM.
        attention_backend: Optional vLLM backend, for example ``TRITON_ATTN``.
        gpu_memory_utilization: Fraction of GPU memory budgeted by vLLM.
        kv_cache_memory_bytes: Explicit KV-cache allocation budget.

    Returns:
        The sampled phase, token IDs and generation settings.
    """
    if sequence_length < 1 or past_length < 0:
        raise ValueError("sequence_length must be positive and past_length nonnegative.")
    if past_length and sequence_length != 1:
        raise ValueError("vLLM decode capture requires sequence_length=1.")
    if kv_cache_memory_bytes < 1:
        raise ValueError("kv_cache_memory_bytes must be positive.")
    if not 0 < gpu_memory_utilization <= 1:
        raise ValueError("gpu_memory_utilization must be in (0, 1].")
    from vllm import LLM, SamplingParams  # pyrefly: ignore [missing-import]

    prompt_length = past_length or sequence_length
    max_model_len = max(16, prompt_length + 2)
    llm = LLM(
        model=model,
        runner="generate",
        load_format="dummy",
        skip_tokenizer_init=True,
        dtype=dtype,
        enforce_eager=True,
        compilation_config={"mode": 0},
        tensor_parallel_size=1,
        distributed_executor_backend="uni",
        worker_extension_cls="yobx.torch.vllm_architecture.ArchitectureWorkerExtension",
        max_model_len=max_model_len,
        max_num_seqs=1,
        max_num_batched_tokens=max_model_len,
        enable_chunked_prefill=False,
        enable_prefix_caching=False,
        kv_cache_memory_bytes=kv_cache_memory_bytes,
        gpu_memory_utilization=gpu_memory_utilization,
        seed=0,
        attention_config={"backend": attention_backend},
    )
    llm.collective_rpc(
        "yobx_install_architecture", args=(os.path.abspath(output), 1 if past_length else 0)
    )
    try:
        generated = llm.generate(
            [{"prompt_token_ids": [0] * prompt_length}],
            SamplingParams(
                temperature=0,
                max_tokens=2 if past_length else 1,
                ignore_eos=True,
                detokenize=False,
            ),
            use_tqdm=False,
        )
    finally:
        captured = llm.collective_rpc("yobx_remove_architecture")
    if not captured or not all(captured):
        raise RuntimeError("vLLM did not execute the requested observable model forward.")
    return {
        "phase": "decode" if past_length else "prefill",
        "prompt_token_ids": [0] * prompt_length,
        "generated_token_ids": list(generated[0].outputs[0].token_ids),
        "enforce_eager": True,
        "compilation_mode": 0,
        "load_format": "dummy",
    }
