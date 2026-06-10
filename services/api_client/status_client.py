"""AIP status API client for reporting batch job progress."""

import logging
import threading
from typing import Any, Dict, Optional, Union

import requests

from config import AIP_STATUS_URL

_logger = logging.getLogger(__name__)

_status_client: Optional["StatusClient"] = None
_status_client_lock = threading.Lock()


class StatusClient:
    """Client for posting job status updates to the AIP status service."""

    def __init__(self, base_url: str, timeout: int = 10) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._session = requests.Session()
        self._session.headers.update(
            {"Content-Type": "application/json", "Accept": "application/json"}
        )

    def report_status(
        self,
        job_id: str,
        service_name: str,
        status: str,
        *,
        domain: Optional[str] = None,
        message: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """POST a status update to /api/status."""
        payload: Dict[str, Any] = {
            "jobId": job_id,
            "serviceName": service_name,
            "status": status,
            "message": message,
            "metadata": metadata or {},
        }
        if domain:
            payload["domain"] = domain

        response = self._session.post(
            f"{self.base_url}/api/status",
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()


def get_status_client() -> StatusClient:
    """Return a singleton StatusClient instance."""
    global _status_client
    if _status_client is None:
        with _status_client_lock:
            if _status_client is None:
                _status_client = StatusClient(AIP_STATUS_URL)
    return _status_client


def report_status_safe(
    job_id: str,
    service_name: Union[str, Any],
    status: Union[str, Any],
    *,
    domain: Optional[str] = None,
    message: str = "",
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Report status without raising; logs warnings on failure."""
    svc = service_name.value if hasattr(service_name, "value") else str(service_name)
    st = status.value if hasattr(status, "value") else str(status)
    try:
        get_status_client().report_status(
            job_id,
            svc,
            st,
            domain=domain,
            message=message,
            metadata=metadata,
        )
        _logger.debug(
            "Status reported jobId=%s service=%s status=%s",
            job_id,
            svc,
            st,
        )
    except Exception as exc:
        _logger.warning(
            "Failed to report status jobId=%s service=%s status=%s: %s",
            job_id,
            svc,
            st,
            exc,
        )
