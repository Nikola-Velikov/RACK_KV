"""Public exception hierarchy."""


class RACKKVError(Exception):
    """Base class for user-facing RACK-KV failures."""


class OptionalDependencyError(RACKKVError, ImportError):
    """A requested optional integration is not installed."""


class UnsupportedModelError(RACKKVError):
    """The selected model architecture has not been verified."""


class UnsupportedConfigurationError(RACKKVError):
    """A configuration asks an integration to make an unsupported guarantee."""


class CertificationBackendError(RACKKVError):
    """Rigorous arithmetic is unavailable or invalid; callers must retain data."""
