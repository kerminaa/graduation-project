"""LungCare AI: pneumonia screening on chest X-rays.

LungCarePipeline is imported lazily so the light modules (localize, report,
advice, hospitals, segmentation helpers) can be used and tested without TensorFlow.
"""


def __getattr__(name):
    """Load the pipeline (and TensorFlow) only when someone asks for it."""
    if name == "LungCarePipeline":
        from .pipeline import LungCarePipeline
        return LungCarePipeline
    raise AttributeError(name)
