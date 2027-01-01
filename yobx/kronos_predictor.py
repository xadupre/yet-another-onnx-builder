"""
Runs the forecasting pipeline of ``KronosPredictor`` with the four graphs exported by
the block builders of :mod:`yobx.torch.in_transformers.builders.kronos`
(``"encode"``, ``"decode_s1"``, ``"decode_s2"`` and ``"decode"``) without importing PyTorch.
The graphs are executed by any callable taking a dictionary of named inputs
and returning a dictionary of named outputs, :func:`make_runner` builds one from a
``ModelProto`` with onnx-light, or from an ``onnxruntime.InferenceSession``.

:class:`KronosOnnxPredictor` reproduces ``KronosPredictor.predict``:

* the series is normalized (mean and standard deviation per column) and clipped,
* the time features (minute, hour, weekday, day, month) are computed from the timestamps,
* the series is encoded into the tokens ``s1`` and ``s2``,
* the future tokens are sampled one at a time with a sliding window of
  ``max_context`` tokens, ``s1`` first, ``s2`` then, with the temperature, top-k and top-p
  filtering of the upstream implementation,
* the last ``max_context`` tokens are decoded, the ``sample_count`` samples are averaged and
  the output is denormalized.

The algorithm follows the MIT-licensed upstream implementation
(https://github.com/shiyu-coder/Kronos), see ``LICENSES-KRONOS.txt``.
"""

from typing import Any, Callable, Dict, Optional

import numpy as np

Runner = Callable[[Dict[str, np.ndarray]], Dict[str, np.ndarray]]


def make_runner(model: Any) -> Runner:
    """
    Wraps a model into a callable running it on named numpy inputs.

    Args:
        model: a ``ModelProto`` (evaluated with the onnx-light ``ReferenceEvaluator``),
            or an object with the interface of ``onnxruntime.InferenceSession``.

    Returns:
        A callable taking a dictionary of inputs and returning a dictionary of outputs.
    """
    if hasattr(model, "get_outputs"):
        names = [o.name for o in model.get_outputs()]
        return lambda feeds: dict(zip(names, model.run(None, feeds)))
    from onnx_light.onnx.reference import ReferenceEvaluator

    sess = ReferenceEvaluator(model)
    return lambda feeds: dict(zip(sess.output_names, sess.run(None, feeds)))


def calc_time_stamps(timestamps: Any) -> np.ndarray:
    """
    Computes the time features of ``calc_time_stamps`` of Kronos.

    Args:
        timestamps: array-like of timestamps, converted into ``datetime64``.

    Returns:
        An INT64 array ``(len(timestamps), 5)`` with the minute, hour, weekday (Monday is 0),
        day of the month (starting at 1) and month (starting at 1).
    """
    t = np.asarray(timestamps, dtype="datetime64[s]")
    minutes = t.astype("datetime64[m]")
    hours = t.astype("datetime64[h]")
    days = t.astype("datetime64[D]")
    months = t.astype("datetime64[M]")
    return np.stack(
        [
            (minutes - hours).astype(np.int64),
            (hours - days).astype(np.int64),
            (days.astype(np.int64) + 3) % 7,
            (days - months).astype(np.int64) + 1,
            months.astype(np.int64) % 12 + 1,
        ],
        axis=-1,
    )


def top_k_top_p_filtering(
    logits: np.ndarray, top_k: int = 0, top_p: float = 1.0, min_tokens_to_keep: int = 1
) -> np.ndarray:
    """
    Filters logits ``(batch, vocabulary)`` like ``top_k_top_p_filtering`` of Kronos:
    top-k has the priority over top-p. Removed tokens get ``-inf``.

    Args:
        logits: logits ``(batch, vocabulary)``.
        top_k: keeps the *top_k* highest logits if positive.
        top_p: nucleus filtering if lower than 1 and *top_k* is not positive.
        min_tokens_to_keep: minimum number of tokens kept.

    Returns:
        The filtered logits, a new array.
    """
    logits = logits.copy()
    if top_k > 0:
        top_k = min(max(top_k, min_tokens_to_keep), logits.shape[-1])
        threshold = np.sort(logits, axis=-1)[..., -top_k][..., None]
        logits[logits < threshold] = -np.inf
        return logits
    if top_p < 1.0:
        order = np.argsort(-logits, axis=-1, kind="stable")
        sorted_logits = np.take_along_axis(logits, order, axis=-1)
        probs = np.exp(sorted_logits - sorted_logits.max(axis=-1, keepdims=True))
        cumulative = np.cumsum(probs / probs.sum(axis=-1, keepdims=True), axis=-1)
        remove = cumulative > top_p
        if min_tokens_to_keep > 1:
            remove[..., :min_tokens_to_keep] = False
        remove[..., 1:] = remove[..., :-1].copy()
        remove[..., 0] = False
        removed = np.zeros_like(remove)
        np.put_along_axis(removed, order, remove, axis=-1)
        logits[removed] = -np.inf
    return logits


def sample_from_logits(
    logits: np.ndarray,
    rng: np.random.Generator,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> np.ndarray:
    """
    Samples one token per row like ``sample_from_logits`` of Kronos.

    Args:
        logits: logits ``(batch, vocabulary)``.
        rng: random generator.
        temperature: the logits are divided by this value.
        top_k: top-k filtering, disabled if not positive.
        top_p: nucleus filtering, disabled if 1 or higher.

    Returns:
        An INT64 array ``(batch, 1)``.
    """
    logits = top_k_top_p_filtering(logits / temperature, top_k=top_k, top_p=top_p)
    logits = logits.astype(np.float64, copy=False)
    weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
    cumulative = np.cumsum(weights, axis=-1)
    cumulative /= cumulative[:, -1:]
    draw = rng.random((logits.shape[0], 1))
    return (draw >= cumulative).sum(axis=-1, keepdims=True, dtype=np.int64)


class KronosOnnxPredictor:
    """
    Reproduces ``KronosPredictor.predict`` with the exported graphs.

    Args:
        encode: runner of the ``"encode"`` graph of the tokenizer.
        decode: runner of the ``"decode"`` graph of the tokenizer.
        decode_s1: runner of the ``"decode_s1"`` graph of the model.
        decode_s2: runner of the ``"decode_s2"`` graph of the model.
        max_context: size of the sliding window of tokens.
        clip: normalized values are clipped to ``[-clip, clip]``.

    Each runner is a callable or anything accepted by :func:`make_runner`.
    """

    def __init__(
        self,
        encode: Any,
        decode: Any,
        decode_s1: Any,
        decode_s2: Any,
        max_context: int = 512,
        clip: float = 5,
    ):
        self.encode = encode if callable(encode) else make_runner(encode)
        self.decode = decode if callable(decode) else make_runner(decode)
        self.decode_s1 = decode_s1 if callable(decode_s1) else make_runner(decode_s1)
        self.decode_s2 = decode_s2 if callable(decode_s2) else make_runner(decode_s2)
        self.max_context = max_context
        self.clip = clip

    def generate(
        self,
        x: np.ndarray,
        x_stamp: np.ndarray,
        y_stamp: np.ndarray,
        pred_len: int,
        T: float = 1.0,
        top_k: int = 0,
        top_p: float = 0.9,
        sample_count: int = 1,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """
        Runs the autoregressive loop of ``auto_regressive_inference`` on normalized series.

        Args:
            x: normalized series ``(batch, sequence, d_in)``.
            x_stamp: INT64 time features of *x* ``(batch, sequence, 5)``.
            y_stamp: INT64 time features of the future ``(batch, pred_len, 5)``.
            pred_len: number of predicted steps, between 1 and ``max_context`` inclusive.
            T: sampling temperature.
            top_k: top-k filtering, disabled if not positive.
            top_p: nucleus filtering, disabled if 1 or higher.
            sample_count: number of samples per series, averaged.
            seed: seed of the random generator.

        Returns:
            The predictions ``(batch, pred_len, d_in)``, still normalized.

        Raises:
            ValueError: if *pred_len* is outside the supported range.
        """
        if not 1 <= pred_len <= self.max_context:
            raise ValueError(
                f"pred_len must be in 1..max_context ({self.max_context}), got {pred_len}."
            )
        rng = np.random.default_rng(seed)
        batch = x.shape[0]
        x = np.clip(x, -self.clip, self.clip).astype(np.float32)

        def repeat(a: np.ndarray) -> np.ndarray:
            return np.repeat(a, sample_count, axis=0)

        x, x_stamp, y_stamp = repeat(x), repeat(x_stamp), repeat(y_stamp)
        encoded = self.encode({"x": x})
        pre, post = encoded["s1_ids"], encoded["s2_ids"]
        initial = x.shape[1]
        full_stamp = np.concatenate([x_stamp, y_stamp], axis=1).astype(np.int64)
        for i in range(pred_len):
            current = initial + i
            start = max(0, current - self.max_context)
            got = self.decode_s1(
                {
                    "s1_ids": pre[:, start:current],
                    "s2_ids": post[:, start:current],
                    "stamp": full_stamp[:, start:current],
                }
            )
            sample_pre = sample_from_logits(got["s1_logits"][:, -1, :], rng, T, top_k, top_p)
            got2 = self.decode_s2({"context": got["context"], "s1_ids": sample_pre})
            sample_post = sample_from_logits(got2["s2_logits"][:, -1, :], rng, T, top_k, top_p)
            pre = np.concatenate([pre, sample_pre], axis=1)
            post = np.concatenate([post, sample_post], axis=1)
        start = max(0, pre.shape[1] - self.max_context)
        z = self.decode({"s1_ids": pre[:, start:], "s2_ids": post[:, start:]})["reconstruction"]
        z = z.reshape(batch, sample_count, z.shape[1], z.shape[2])
        return z.mean(axis=1)[:, -pred_len:, :]

    def predict(
        self,
        x: np.ndarray,
        x_timestamp: Any,
        y_timestamp: Any,
        pred_len: int,
        T: float = 1.0,
        top_k: int = 0,
        top_p: float = 0.9,
        sample_count: int = 1,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """
        Forecasts the next steps of a series like ``KronosPredictor.predict``.

        Args:
            x: series ``(sequence, d_in)`` without NaN values.
            x_timestamp: timestamps of *x*, ``sequence`` values.
            y_timestamp: timestamps of the predictions, ``pred_len`` values.
            pred_len: number of predicted steps, between 1 and ``max_context`` inclusive.
            T: sampling temperature.
            top_k: top-k filtering, disabled if not positive.
            top_p: nucleus filtering, disabled if 1 or higher.
            sample_count: number of samples averaged.
            seed: seed of the random generator.

        Returns:
            The predictions ``(pred_len, d_in)``, denormalized.
        """
        x = np.asarray(x, dtype=np.float32)
        if np.isnan(x).any():
            raise ValueError("x contains NaN values.")
        x_stamp = calc_time_stamps(x_timestamp)
        y_stamp = calc_time_stamps(y_timestamp)
        if x.shape[0] != x_stamp.shape[0]:
            raise ValueError(
                f"x has {x.shape[0]} rows but x_timestamp has {x_stamp.shape[0]} values."
            )
        if y_stamp.shape[0] != pred_len:
            raise ValueError(
                f"y_timestamp has {y_stamp.shape[0]} values but pred_len is {pred_len}."
            )
        mean, std = x.mean(axis=0), x.std(axis=0)
        normalized = np.clip((x - mean) / (std + 1e-5), -self.clip, self.clip)
        preds = self.generate(
            normalized[None],
            x_stamp[None],
            y_stamp[None],
            pred_len,
            T,
            top_k,
            top_p,
            sample_count,
            seed,
        )
        return preds[0] * (std + 1e-5) + mean
