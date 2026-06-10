"""Context variable for extract-template batch status reporting."""

from contextvars import ContextVar
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class StatusContext:
    """Active batch job context for per-file status updates."""

    jobid: str
    domain: str
    enabled: bool = True


_status_context: ContextVar[Optional[StatusContext]] = ContextVar(
    "status_context", default=None
)


def get_status_context() -> Optional[StatusContext]:
    """Return the current status reporting context, if any."""
    return _status_context.get()


def set_status_context(ctx: StatusContext) -> object:
    """Set status context; returns token for reset_status_context."""
    return _status_context.set(ctx)


def reset_status_context(token: object) -> None:
    """Reset status context to the previous value."""
    _status_context.reset(token)
