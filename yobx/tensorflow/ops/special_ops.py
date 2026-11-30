from typing import Any, Dict, List
import tensorflow as tf
from ..register import register_tf_op_converter
from ...typing import GraphBuilderExtendedProtocol


@register_tf_op_converter(("PreventGradient", "StopGradient"))
def convert_gradient_barrier(
    g: GraphBuilderExtendedProtocol, sts: Dict[str, Any], outputs: List[str], op: tf.Operation
) -> str:
    """Converts TensorFlow gradient barriers to ONNX Identity for inference."""
    return g.op.Identity(op.inputs[0].name, outputs=outputs[:1], name=op.name)
