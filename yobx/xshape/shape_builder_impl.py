"""Defines the inference modes accepted by the native shape adapter."""

from enum import IntEnum


class InferenceMode(IntEnum):
    """Selects no inference or native shape/type inference."""

    NOTHING = 0
    SHAPE = 1
    TYPE = 2
