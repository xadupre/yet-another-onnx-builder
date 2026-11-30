"""
Converter for the TF ``Conv2D`` op → ONNX ``Conv``.

TensorFlow ``Conv2D`` uses:

* **Input layout**: NHWC (batch, height, width, channels)
* **Filter layout**: HWIO (kernel_h, kernel_w, in_channels, out_channels)

ONNX ``Conv`` expects:

* **X layout**: NCHW (batch, channels, height, width)
* **W layout**: OIHW (out_channels, in_channels, kernel_h, kernel_w)

The converter inserts ``Transpose`` nodes to bridge the two conventions:

1. Input:  NHWC → NCHW  (``perm=[0, 3, 1, 2]``)
2. Filter: HWIO → OIHW  (``perm=[3, 2, 0, 1]``)
3. ONNX ``Conv`` is emitted.
4. Output: NCHW → NHWC  (``perm=[0, 2, 3, 1]``)

Padding is expressed as explicit ``pads`` rather than ``auto_pad`` so that
ONNX shape inference can propagate output shapes even when the batch dimension
is dynamic.
"""

import math
from typing import Any, Dict, List, Optional

import numpy as np
import tensorflow as tf

from ..register import register_tf_op_converter
from ...typing import GraphBuilderExtendedProtocol


def _explicit_pads(
    padding: str,
    kernel_shape: List[int],
    strides: List[int],
    dilations: List[int],
    input_spatial: List[Optional[int]],
) -> List[int]:
    """
    Returns ONNX-style explicit ``pads`` ``[h_beg, w_beg, h_end, w_end]``.

    For ``"VALID"`` all pads are zero.  For ``"SAME"`` pads are computed using
    TF's *SAME_UPPER* rule; raises ``ValueError`` when a spatial dim is unknown.
    """
    if padding == "VALID":
        return [0] * (len(kernel_shape) * 2)

    # SAME_UPPER
    begins, ends = [], []
    for in_size, k, s, d in zip(input_spatial, kernel_shape, strides, dilations):
        if in_size is None:
            raise ValueError("Cannot compute explicit SAME pads for a dynamic spatial dimension.")
        effective_k = (k - 1) * d + 1
        out_size = math.ceil(in_size / s)
        total = max(0, (out_size - 1) * s + effective_k - in_size)
        begins.append(total // 2)
        ends.append(total - total // 2)
    return begins + ends


@register_tf_op_converter("Conv2D")
def convert_conv2d(
    g: GraphBuilderExtendedProtocol, sts: Dict[str, Any], outputs: List[str], op: tf.Operation
) -> str:
    """
    Converts TF ``Conv2D`` (NHWC / HWIO) → ONNX ``Conv`` (NCHW / OIHW).

    Dilations and strides are extracted from the 4-element NHWC-ordered
    attribute lists; only the spatial components (indices 1 and 2) are
    forwarded to the ONNX node.  Padding is expressed as explicit pads so
    that ONNX shape inference works with a dynamic batch dimension.
    """
    data_format = op.get_attr("data_format").decode()
    if data_format != "NHWC":
        raise NotImplementedError(f"Conv2D with data_format={data_format!r} is not supported.")

    strides = list(op.get_attr("strides"))  # [1, sH, sW, 1]
    dilations = list(op.get_attr("dilations"))  # [1, dH, dW, 1]
    padding_raw = op.get_attr("padding")
    padding = padding_raw.decode() if isinstance(padding_raw, bytes) else padding_raw

    onnx_strides = strides[1:3]
    onnx_dilations = dilations[1:3]

    # Filter shape is HWIO: [kH, kW, in_ch, out_ch]
    filter_shape = op.inputs[1].shape.as_list()
    kernel_shape = filter_shape[:2]  # [kH, kW]

    nhwc_shape = op.inputs[0].shape.as_list()  # [N, H, W, C]
    input_spatial = nhwc_shape[1:3]  # [H, W]

    try:
        pads = _explicit_pads(padding, kernel_shape, onnx_strides, onnx_dilations, input_spatial)
        conv_kwargs: Dict[str, Any] = dict(
            strides=onnx_strides, dilations=onnx_dilations, pads=pads
        )
    except ValueError:
        auto_pad = "SAME_UPPER" if padding == "SAME" else "VALID"
        conv_kwargs = dict(strides=onnx_strides, dilations=onnx_dilations, auto_pad=auto_pad)

    # Input: NHWC → NCHW
    x_nchw = g.op.Transpose(op.inputs[0].name, perm=[0, 3, 1, 2], name=f"{op.name}_in_t")
    # Filter: HWIO → OIHW
    w_oihw = g.op.Transpose(op.inputs[1].name, perm=[3, 2, 0, 1], name=f"{op.name}_w_t")
    # ONNX Conv (NCHW)
    y_nchw = g.op.Conv(x_nchw, w_oihw, name=f"{op.name}_conv", **conv_kwargs)
    # Output: NCHW → NHWC
    return g.op.Transpose(y_nchw, perm=[0, 2, 3, 1], outputs=outputs[:1], name=op.name)


@register_tf_op_converter("DepthwiseConv2dNative")
def convert_depthwise_conv2d(
    g: GraphBuilderExtendedProtocol, sts: Dict[str, Any], outputs: List[str], op: tf.Operation
) -> str:
    """Converts TensorFlow depthwise convolution to ONNX grouped convolution."""
    x, w = op.inputs
    data_format = op.get_attr("data_format").decode()
    if data_format not in {"NHWC", "NCHW"}:
        raise NotImplementedError(f"{op.type} with data_format={data_format!r} is not supported.")
    nhwc = data_format == "NHWC"
    spatial_axes = [1, 2] if nhwc else [2, 3]
    kernel_h, kernel_w, channels, multiplier = w.shape.with_rank(4).as_list()
    if channels is None:
        channels = x.shape.with_rank(4).as_list()[3 if nhwc else 1]
    if channels is None:
        raise NotImplementedError(f"{op.type} requires a static input channel count.")
    tf_strides = op.get_attr("strides")
    tf_dilations = op.get_attr("dilations")
    strides = [tf_strides[i] for i in spatial_axes]
    dilations = [tf_dilations[i] for i in spatial_axes]
    padding = op.get_attr("padding").decode()
    kwargs: Dict[str, Any] = {}
    if padding == "EXPLICIT":
        explicit = op.get_attr("explicit_paddings")
        kwargs["pads"] = [explicit[2 * i + side] for side in range(2) for i in spatial_axes]
    elif padding == "SAME":
        input_shape = x.shape.with_rank(4).as_list()
        spatial_shape = [input_shape[i] for i in spatial_axes]
        # With stride 1 the padding depends only on the effective kernel size.
        if strides == [1, 1]:
            spatial_shape = [1, 1]
        if kernel_h is not None and kernel_w is not None and None not in spatial_shape:
            kwargs["pads"] = _explicit_pads(
                padding, [kernel_h, kernel_w], strides, dilations, spatial_shape
            )
        else:
            kwargs["auto_pad"] = "SAME_UPPER"
    elif padding != "VALID":
        raise NotImplementedError(f"{op.type} with padding={padding!r} is not supported.")

    x_nchw = g.op.Transpose(x.name, perm=[0, 3, 1, 2], name=f"{op.name}_in_t") if nhwc else x.name
    # [H, W, C, M] -> [C, M, H, W] -> [C*M, 1, H, W].
    w_cmhw = g.op.Transpose(w.name, perm=[2, 3, 0, 1], name=f"{op.name}_w_t")
    out_channels = -1 if multiplier is None else channels * multiplier
    w_oihw = g.op.Reshape(
        w_cmhw, np.array([out_channels, 1, 0, 0], dtype=np.int64), name=f"{op.name}_w_reshape"
    )
    y = g.op.Conv(
        x_nchw,
        w_oihw,
        group=channels,
        strides=strides,
        dilations=dilations,
        outputs=1 if nhwc else outputs[:1],
        name=f"{op.name}_conv" if nhwc else op.name,
        **kwargs,
    )
    return g.op.Transpose(y, perm=[0, 2, 3, 1], outputs=outputs[:1], name=op.name) if nhwc else y
