class FraudDetectionError(Exception):
    """Base exception for all application-specific errors."""
    status_code = 500

    def __init__(self, message, status_code=None, payload=None):
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code
        self.payload = payload

    def to_dict(self):
        result = dict(self.payload or {})
        result["error"] = self.message
        return result


class InvalidInputError(FraudDetectionError):
    """Raised when the client sends malformed or incomplete data."""
    status_code = 400


class ModelNotLoadedError(FraudDetectionError):
    """Raised when the production model bundle can't be loaded."""
    status_code = 503


class FileTooLargeError(FraudDetectionError):
    """Raised when an uploaded file exceeds the configured size limit."""
    status_code = 413