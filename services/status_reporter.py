"""Helpers for extract-template batch status reporting."""

from typing import Any, Dict, Optional, Union

from config import STATUS_REPORTING_ENABLED
from services.api_client.status_client import report_status_safe
from services.status_context import get_status_context


def report_batch_status(
    job_id: str,
    domain: str,
    service_name: Union[str, Any],
    status: Union[str, Any],
    *,
    message: str = "",
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Report batch status when STATUS_REPORTING_ENABLED is true."""
    if not STATUS_REPORTING_ENABLED:
        return
    report_status_safe(
        job_id,
        service_name,
        status,
        domain=domain,
        message=message,
        metadata=metadata,
    )


def report_from_context(
    service_name: Union[str, Any],
    status: Union[str, Any],
    *,
    message: str = "",
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Report status using the active StatusContext, if enabled."""
    ctx = get_status_context()
    if ctx is None or not ctx.enabled:
        return
    report_batch_status(
        ctx.jobid,
        ctx.domain,
        service_name,
        status,
        message=message,
        metadata=metadata,
    )
