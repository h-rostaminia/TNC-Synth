"""Offline preconditions shared by the decision and policy modules."""

LABEL = "tnc-synth.io/r5-run"


class LabStop(ValueError):
    """The proposed operation violates a study precondition."""


def require(condition, code):
    if not condition:
        raise LabStop(code)
