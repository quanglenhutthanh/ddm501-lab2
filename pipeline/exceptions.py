"""Errors that stop the pipeline."""


class PipelineError(Exception):
    """Base class for errors raised by the pipeline."""


class DataIngestionError(PipelineError):
    """The ratings could not be downloaded or read."""


class DataValidationError(PipelineError):
    """The ratings were read, but their quality is not good enough to train on."""


class RegistryError(PipelineError):
    """No model can be registered or promoted."""
