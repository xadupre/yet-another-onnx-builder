"""Preserves the historical ShapeBuilder import for native shape inference."""

from .native_shape_inference import NativeShapeInference

ShapeBuilder = NativeShapeInference

__all__ = ["ShapeBuilder"]
