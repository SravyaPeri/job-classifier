"""Custom exception hierarchy for the application."""


class ClassifierError(Exception):

    def __init__(self, message: str, context: dict | None = None):
        super().__init__(message)
        self.message = message
        self.context = context or {}

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(message={self.message!r}, context={self.context})"


# Data errors

class DataValidationError(ClassifierError):
    """Raised when input data fails schema or content validation."""


class InsufficientDataError(ClassifierError):
    """Raised when the dataset is too small to train reliably."""


# Model errors

class ModelNotFoundError(ClassifierError):
    """Raised when a requested model version does not exist."""


class ModelLoadError(ClassifierError):
    """Raised when a model file cannot be deserialized."""


class ModelNotReadyError(ClassifierError):
    """Raised when a prediction is requested before a model is loaded."""


class TrainingError(ClassifierError):
    """Raised when the training pipeline encounters an unrecoverable error."""


# Storage errors

class StorageError(ClassifierError):
    """Raised when an S3 operation fails."""


class ArtifactUploadError(StorageError):
    """Raised when a model artifact cannot be uploaded to S3."""


class ArtifactDownloadError(StorageError):
    """Raised when a model artifact cannot be downloaded from S3."""


# API errors

class PredictionError(ClassifierError):
    """Raised when inference fails for a given input."""
