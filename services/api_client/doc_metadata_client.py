"""Document metadata API client.

This module provides a client for interacting with external document metadata
service APIs. The caller provides an auth token (validated by the API layer);
the client uses it for fetching document types and their extraction keys.
"""

import logging
import threading
from typing import Dict, List

import requests


class DocMetadataClient:
    """Client for document metadata service APIs.

    Uses a caller-provided auth token for all requests. Token validation
    is performed by the API layer before calling this client.

    Attributes:
        doc_metadata_base_url: Base URL for document metadata service.
        _session: Requests session for connection pooling.
    """

    def __init__(
        self,
        doc_metadata_base_url: str,
        timeout: int = 30
    ) -> None:
        """Initialize DocMetadataClient.

        Args:
            doc_metadata_base_url: Base URL for document metadata service (e.g., http://10.4.10.182:8096).
            timeout: Request timeout in seconds (default: 30).
        """
        self.doc_metadata_base_url = doc_metadata_base_url.rstrip('/')
        self.timeout = timeout

        self._session = requests.Session()
        self._session.headers.update({
            "Content-Type": "application/json",
            "Accept": "application/json"
        })
        self._lock = threading.RLock()

    def get_document_types(self, auth_token: str) -> List[Dict]:
        """Fetch all available document types from API.

        Args:
            auth_token: Caller-provided JWT token (validated by API layer).

        Returns:
            List[Dict]: List of document type dictionaries with 'id' and 'name' keys.
                      Returns empty list on error.
        """
        with self._lock:
            try:
                url = f"{self.doc_metadata_base_url}/doc-metadata-service/api/v1/doc-types/getdocTypes"
                headers = {"Authorization": f"Bearer {auth_token}"}

                logging.debug("Fetching document types from API...")
                response = self._session.get(url, headers=headers, timeout=self.timeout)

                if response.status_code == 200:
                    data = response.json()
                    if data.get("success") and "data" in data:
                        doc_types = []
                        for item in data["data"]:
                            doc_types.append({
                                "id": item.get("id"),
                                "name": item.get("name", "")
                            })
                        logging.info(f"Fetched {len(doc_types)} document types from API")
                        return doc_types
                    else:
                        logging.warning(f"API response indicates failure: {data.get('message', 'Unknown error')}")
                        return []
                elif response.status_code == 401:
                    logging.warning("Document metadata API returned 401 Unauthorized")
                    return []
                else:
                    logging.error(
                        f"Failed to fetch document types. Status: {response.status_code}, "
                        f"Response: {response.text}"
                    )
                    return []

            except requests.exceptions.RequestException as e:
                logging.error(f"Error fetching document types: {str(e)}", exc_info=True)
                return []
            except Exception as e:
                logging.error(f"Unexpected error fetching document types: {str(e)}", exc_info=True)
                return []

    def get_document_type_indices(self, doc_type_id: str, auth_token: str) -> List[Dict]:
        """Fetch extraction keys (indices) for a specific document type.

        Args:
            doc_type_id: The document type ID (from get_document_types response).
            auth_token: Caller-provided JWT token (validated by API layer).

        Returns:
            List[Dict]: List of index dictionaries with 'id', 'index_id', 'name', and 'required' keys.
                      Returns empty list on error.
        """
        with self._lock:
            try:
                url = f"{self.doc_metadata_base_url}/doc-metadata-service/api/v1/doc-types/getDocTypeIndices"
                headers = {"Authorization": f"Bearer {auth_token}"}
                params = {"docTypeId": doc_type_id}

                logging.debug(f"Fetching indices for document type ID {doc_type_id} from API...")
                response = self._session.get(url, headers=headers, params=params, timeout=self.timeout)

                if response.status_code == 200:
                    data = response.json()
                    if data.get("status") == "success" and "doc_type_indices_data" in data:
                        indices_data = data["doc_type_indices_data"]
                        indices = indices_data.get("indices", [])

                        result = []
                        for item in indices:
                            raw_index_id = item.get("index_id")
                            result.append({
                                "id": item.get("id"),
                                "index_id": str(raw_index_id).strip() if raw_index_id is not None else "",
                                "name": item.get("name", ""),
                                "required": item.get("required", "0")
                            })
                        logging.debug(f"Fetched {len(result)} indices for document type ID {doc_type_id}")
                        return result
                    else:
                        logging.warning(
                            f"API response indicates failure for doc_type_id {doc_type_id}: "
                            f"{data.get('message', 'Unknown error')}"
                        )
                        return []
                elif response.status_code == 401:
                    logging.warning(f"Document metadata API returned 401 for doc_type_id {doc_type_id}")
                    return []
                else:
                    logging.error(
                        f"Failed to fetch indices for doc_type_id {doc_type_id}. "
                        f"Status: {response.status_code}, Response: {response.text}"
                    )
                    return []

            except requests.exceptions.RequestException as e:
                logging.error(
                    f"Error fetching indices for doc_type_id {doc_type_id}: {str(e)}",
                    exc_info=True
                )
                return []
            except Exception as e:
                logging.error(
                    f"Unexpected error fetching indices for doc_type_id {doc_type_id}: {str(e)}",
                    exc_info=True
                )
                return []
