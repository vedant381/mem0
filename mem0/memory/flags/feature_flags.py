import os
import functools
import warnings

_ENV_VAR = "MEM0_REFACTOR_ENABLE"
_LEGACY_ENV_VAR = "MEM0_LEGACY_ENABLE"

# Single-run warning guard
_legacy_warned = False


def is_refactor_enabled() -> bool:
    """
    Refactor path enablement (Phase 1 migration - default ON).

    Behavior:
      - Refactor architecture is ALWAYS enabled by default.
      - Setting MEM0_LEGACY_ENABLE to a truthy value (1,true,yes,on) forces legacy path
        and emits a DeprecationWarning (one time per process).
      - MEM0_REFACTOR_ENABLE is retained for backward compatibility but no longer
        disables the refactor when unset or set to "0".

    This phased approach allows downstream users to temporarily opt back into the
    legacy implementation for troubleshooting while signaling imminent removal.

    Returns:
      True  -> Use refactored repository + orchestrators.
      False -> Use legacy path (deprecated).
    """
    global _legacy_warned
    legacy_value = os.environ.get(_LEGACY_ENV_VAR, "0").strip().lower()
    if legacy_value in {"1", "true", "yes", "on"}:
        if not _legacy_warned:
            warnings.warn(
                "Legacy memory path enabled via MEM0_LEGACY_ENABLE; this mode is deprecated and will be removed in a future release.",
                DeprecationWarning,
                stacklevel=2,
            )
            _legacy_warned = True
        return False
    # Refactor always on unless explicit legacy override
    return True


def with_refactor_enabled(func):
    """
    Decorator placeholder for future differential behavior.
    Currently just invokes the wrapped function; can be extended to
    branch legacy vs refactored logic transparently.
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)
    return wrapper


class FeatureFlags:
    """
    Snapshot of feature flags for easier dependency injection.
    """
    def __init__(self):
        self.refactor_enabled = is_refactor_enabled()

    def reload(self):
        self.refactor_enabled = is_refactor_enabled()


__all__ = ["is_refactor_enabled", "with_refactor_enabled", "FeatureFlags"]
