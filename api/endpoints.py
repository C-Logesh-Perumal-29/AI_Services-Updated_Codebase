"""FastAPI endpoints.

This module defines all API endpoints for the Document Text Extractor service,
including text extraction, template management, and system metrics.
"""

import asyncio
import csv
import datetime
import logging
import os
import re
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Optional

from fastapi import Depends, File, HTTPException, UploadFile, Query

# Import app from main - imported after app creation to avoid circular imports
from api.main import app
from api.dependencies import get_validated_auth_token
from config import BASE_URL, FASTAPI_PORT, MAX_FILE_SIZE_MB, MODEL, UPLOADS_FOLDER
from models import (
    BatchExtractTemplateDocument,
    BatchExtractTemplateResponse,
    DocumentIndexItem,
    DocumentsFile,
    BatchProcessingResponse,
    ExtractionResponse,
    FileExtractionData,
    FileProcessingResult,
    FileWiseSummaryResult,
    FolderProcessRequest,
    FolderProcessResponse,
    HealthResponse,
    TemplateDetailResponse,
    TemplateKeyInfo,
    TemplateListResponse,
)
from services.ai import (
    detect_document_type,
    extract_dynamic_key_value_pairs,
    extract_structured_data,
    summarize_text,
)
from services.extraction import (
    process_docx_hybrid,
    process_image_hybrid,
    process_pdf_hybrid_enhanced,
)
from services.template import (
    TEMPLATES,
    get_available_template_types,
    get_template_description,
    get_template_key_names,
    get_template_keys,
    get_template_by_id,
    load_templates,
    normalize_document_type,
)
from utils import (
    apply_empty_field_handling_to_structured_data,
    cleanup_file,
    is_extraction_error,
    log_extraction_details,
    parse_extraction_error_reason,
    validate_required_keys,
)

# Thread pool and per-jobid locks for parallel batch extract-template
_batch_executor = ThreadPoolExecutor(max_workers=10, thread_name_prefix="batch_extract")
_jobid_locks: Dict[str, asyncio.Lock] = {}
_jobid_locks_mutex = asyncio.Lock()


def _normalize_jobid_for_lock(jobid: str) -> str:
    """Normalize jobid for lock key so same logical job serializes."""
    return (jobid or "").strip().lower()


def _report_batch_template_failed(
    jobid: str,
    domain: str,
    message: str,
    *,
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Report BATCH_FAILED to the AIP status API for extract-template batch errors."""
    from services.status_constants import BatchStatus, ServiceName
    from services.status_reporter import report_batch_status

    meta = dict(metadata or {})
    meta.setdefault("error", message)
    report_batch_status(
        jobid,
        domain,
        ServiceName.BATCH_PROCESSOR,
        BatchStatus.BATCH_FAILED,
        message=message,
        metadata=meta,
    )


def _sanitize_domain(domain: str) -> str:
    """Validate a domain string safe for using as a folder name.

    Rejects path traversal and directory separators.
    """
    if domain is None:
        raise HTTPException(status_code=400, detail="DOMAIN_REQUIRED")
    d = str(domain).strip()
    if not d:
        raise HTTPException(status_code=400, detail="INVALID_DOMAIN: empty")
    if ".." in d:
        raise HTTPException(status_code=400, detail="INVALID_DOMAIN: contains '..'")
    if "/" in d or "\\" in d:
        raise HTTPException(status_code=400, detail="INVALID_DOMAIN: contains path separator")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", d):
        raise HTTPException(
            status_code=400,
            detail="INVALID_DOMAIN: allowed chars are [A-Za-z0-9._-]",
        )
    return d


def _sync_validate_document_type(document_type: str, auth_token: str) -> str:
    """Validate and normalize document_type against available templates. Runs in thread pool.
    Returns normalized document_type if valid.
    Raises ValueError('TEMPLATES_UNAVAILABLE') if no templates; ValueError('INVALID_DOCUMENT_TYPE', available_types) if not found."""
    load_templates(auth_token=auth_token)
    available_types = get_available_template_types()
    if not available_types:
        raise ValueError("TEMPLATES_UNAVAILABLE")
    normalized = normalize_document_type(document_type.strip())
    if normalized not in available_types:
        raise ValueError("INVALID_DOCUMENT_TYPE", available_types)
    return normalized


def _extraction_failure_response(filename: Optional[str], message: str) -> ExtractionResponse:
    """Build response body for operational failures; HTTP status remains 200."""
    return ExtractionResponse(
        success=False,
        filename=filename or "unknown",
        text="",
        accuracy=0.0,
        timestamp=datetime.datetime.now().isoformat(),
        message=message,
    )


def _batch_processing_failure(jobid: str, message: str) -> BatchProcessingResponse:
    """Batch extract-text / extract-summary operational failure; HTTP 200."""
    return BatchProcessingResponse(
        success=False,
        jobid=jobid or "unknown",
        output_file="",
        files=[],
        message=message,
        timestamp=datetime.datetime.now().isoformat(),
    )


def _folder_process_failure(folder_path: str, message: str, processing_time: float = 0.0) -> FolderProcessResponse:
    """Folder batch operational failure; HTTP 200."""
    return FolderProcessResponse(
        success=False,
        folder_path=folder_path or "",
        total_files=0,
        successful=0,
        failed=0,
        processing_time=processing_time,
        files=[],
        message=message,
        timestamp=datetime.datetime.now().isoformat(),
    )


def _template_detail_failure(message: str) -> TemplateDetailResponse:
    """GET /templates/{id} operational failure; HTTP 200."""
    return TemplateDetailResponse(
        success=False,
        document_type="",
        description="",
        keys=[],
        timestamp=datetime.datetime.now().isoformat(),
        message=message,
    )


def _sync_extract_text(temp_file_path: str, file_ext: str, filename: str) -> Dict[str, Any]:
    """Run blocking text extraction in a thread. Returns dict with result, accuracy, method, extraction_time."""
    result = ""
    accuracy = 0.0
    method = ""
    extraction_time = 0.0
    if file_ext == 'pdf':
        result, total_time, extraction_time, method, accuracy = process_pdf_hybrid_enhanced(temp_file_path)
    elif file_ext == 'docx':
        result, total_time, extraction_time, images_extracted, accuracy = process_docx_hybrid(temp_file_path)
        method = "DOCX Hybrid"
    else:
        result, total_time, extraction_time, accuracy = process_image_hybrid(temp_file_path)
        method = "AI OCR"
    if result is None:
        result = ""
    else:
        result = str(result)
    accuracy = float(accuracy) if accuracy else 0.0
    extraction_time = float(extraction_time) if extraction_time else 0.0
    return {"result": result, "accuracy": accuracy, "method": method, "extraction_time": extraction_time}


def _sync_extract_template(
    temp_file_path: str,
    file_ext: str,
    filename: str,
    document_type: Optional[str] = None,
    auth_token: Optional[str] = None,
) -> Dict[str, Any]:
    """Run blocking template extraction in a thread. Returns dict with result, accuracy, method,
    extraction_time, document_type, structured_data, template_confidence, document_type_detection_time,
    error_message, validation_passed, missing_required_keys, validation_details. Sets no_text_extracted=True when no text."""
    result = ""
    accuracy = 0.0
    method = ""
    extraction_time = 0.0
    if file_ext == 'pdf':
        result, total_time, extraction_time, method, accuracy = process_pdf_hybrid_enhanced(temp_file_path)
    elif file_ext == 'docx':
        result, total_time, extraction_time, images_extracted, accuracy = process_docx_hybrid(temp_file_path)
        method = "DOCX Hybrid"
    else:
        result, total_time, extraction_time, accuracy = process_image_hybrid(temp_file_path)
        method = "AI OCR"
    if result is None:
        result = ""
    else:
        result = str(result)
    try:
        accuracy = float(accuracy) if accuracy else 0.0
        accuracy = max(0.0, min(100.0, accuracy))
    except (ValueError, TypeError):
        accuracy = 0.0
    try:
        extraction_time = float(extraction_time) if extraction_time else 0.0
        extraction_time = max(0.0, extraction_time)
    except (ValueError, TypeError):
        extraction_time = 0.0

    document_type_detection_time = 0.0
    error_message = None
    structured_data = {}
    template_confidence = 0.0
    validation_passed = None
    missing_required_keys = None
    validation_details = None

    if not result or not result.strip():
        return {
            "result": result, "accuracy": accuracy, "method": method, "extraction_time": extraction_time,
            "document_type": None, "structured_data": {}, "template_confidence": 0.0,
            "document_type_detection_time": 0.0, "error_message": None,
            "validation_passed": None, "missing_required_keys": None, "validation_details": None,
            "no_text_extracted": True
        }

    if not document_type:
        detection_start = time.time()
        try:
            doc_type, confidence = detect_document_type(result)
            document_type = doc_type
            template_confidence = confidence
            document_type_detection_time = time.time() - detection_start
        except Exception:
            document_type = "others"
            template_confidence = 0.0
            document_type_detection_time = time.time() - detection_start
            error_message = "Document type detection failed"
    else:
        template_confidence = 100.0
        document_type_detection_time = 0.0

    if document_type and document_type != "unknown":
        try:
            if document_type == "others":
                structured_data = extract_dynamic_key_value_pairs(result)
            else:
                try:
                    template_keys = (
                        get_template_key_names(document_type, auth_token)
                        if auth_token
                        else []
                    )
                    if template_keys:
                        structured_data = extract_structured_data(result, document_type, template_keys)
                    else:
                        structured_data = extract_dynamic_key_value_pairs(result)
                except Exception:
                    structured_data = extract_dynamic_key_value_pairs(result)
        except Exception:
            structured_data = {}
            error_message = "Structured data extraction failed"
    else:
        document_type = "others"
        try:
            structured_data = extract_dynamic_key_value_pairs(result)
            template_confidence = 30.0 if template_confidence == 0.0 else template_confidence
        except Exception:
            structured_data = {}
            template_confidence = 0.0
            error_message = "Dynamic extraction failed"

    if structured_data and document_type and document_type not in ("unknown", "others"):
        try:
            validation_passed, missing_required_keys, validation_details = validate_required_keys(
                structured_data, document_type, auth_token
            )
        except Exception:
            validation_passed = None
            missing_required_keys = None
            validation_details = None

    structured_data = apply_empty_field_handling_to_structured_data(structured_data or {})

    return {
        "result": result, "accuracy": accuracy, "method": method, "extraction_time": extraction_time,
        "document_type": document_type, "structured_data": structured_data, "template_confidence": template_confidence,
        "document_type_detection_time": document_type_detection_time, "error_message": error_message,
        "validation_passed": validation_passed, "missing_required_keys": missing_required_keys,
        "validation_details": validation_details, "no_text_extracted": False
    }


def _sync_extract_summary(temp_file_path: str, file_ext: str, filename: str) -> Dict[str, Any]:
    """Run blocking text extraction and summarization in a thread. Returns dict with result, accuracy, method, extraction_time, summary, summarization_time."""
    result = ""
    accuracy = 0.0
    method = ""
    extraction_time = 0.0
    summary = ""
    summarization_time = 0.0
    if file_ext == 'pdf':
        result, total_time, extraction_time, method, accuracy = process_pdf_hybrid_enhanced(temp_file_path)
    elif file_ext == 'docx':
        result, total_time, extraction_time, images_extracted, accuracy = process_docx_hybrid(temp_file_path)
        method = "DOCX Hybrid"
    else:
        result, total_time, extraction_time, accuracy = process_image_hybrid(temp_file_path)
        method = "AI OCR"
    if result is None:
        result = ""
    else:
        result = str(result)
    accuracy = float(accuracy) if accuracy else 0.0
    extraction_time = float(extraction_time) if extraction_time else 0.0
    if result and result.strip():
        summarization_start = time.time()
        try:
            summary = summarize_text(result)
            summarization_time = time.time() - summarization_start
        except (MemoryError, TimeoutError, Exception):
            summarization_time = time.time() - summarization_start
            summary = ""
    return {
        "result": result, "accuracy": accuracy, "method": method, "extraction_time": extraction_time,
        "summary": summary, "summarization_time": summarization_time
    }


def _sync_compute_metrics(csv_file: str) -> Dict[str, Any]:
    """Read CSV and compute metrics in a thread. Raises IOError, OSError, csv.Error on failure."""
    with open(csv_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        return {"message": "No extraction history available", "total_extractions": 0}
    total = len(rows)
    accuracy_values = []
    time_values = []
    for row in rows:
        try:
            accuracy_field = row.get('extraction_accuracy') or row.get('accuracy_score')
            if accuracy_field and accuracy_field != 'N/A':
                acc_str = str(accuracy_field).replace('%', '').strip()
                if acc_str and acc_str != 'N/A':
                    accuracy_values.append(float(acc_str))
        except (ValueError, KeyError, TypeError):
            pass
        try:
            time_field = row.get('total_time_taken') or row.get('time_taken')
            if time_field and time_field != 'N/A':
                time_str = str(time_field).replace('s', '').strip()
                if time_str and time_str != 'N/A':
                    time_values.append(float(time_str))
        except (ValueError, KeyError, TypeError):
            pass
    avg_accuracy = sum(accuracy_values) / len(accuracy_values) if accuracy_values else 0.0
    avg_time = sum(time_values) / len(time_values) if time_values else 0.0
    methods = {}
    document_types = {}
    total_words = 0
    total_characters = 0
    successful_extractions = 0
    failed_extractions = 0
    for row in rows:
        try:
            method = row.get('method', 'Unknown')
            methods[method] = methods.get(method, 0) + 1
            doc_type = row.get('document_type', 'N/A')
            if doc_type and doc_type != 'N/A':
                document_types[doc_type] = document_types.get(doc_type, 0) + 1
            try:
                words = row.get('total_words', '0')
                if words and words != 'N/A':
                    total_words += int(words)
            except (ValueError, TypeError):
                pass
            try:
                chars = row.get('total_characters', '0')
                if chars and chars != 'N/A':
                    total_characters += int(chars)
            except (ValueError, TypeError):
                pass
            error_msg = row.get('error_message', 'N/A')
            if error_msg and error_msg != 'N/A':
                failed_extractions += 1
            else:
                successful_extractions += 1
        except (KeyError, AttributeError):
            methods['Unknown'] = methods.get('Unknown', 0) + 1
    success_rate = (successful_extractions / total * 100) if total > 0 else 0.0
    avg_words = total_words / total if total > 0 else 0
    avg_characters = total_characters / total if total > 0 else 0
    return {
        "total_extractions": total,
        "successful_extractions": successful_extractions,
        "failed_extractions": failed_extractions,
        "success_rate": f"{success_rate:.1f}%",
        "average_accuracy": f"{avg_accuracy:.1f}%",
        "average_time": f"{avg_time:.2f}s",
        "average_words_per_extraction": int(avg_words),
        "average_characters_per_extraction": int(avg_characters),
        "total_words_extracted": total_words,
        "total_characters_extracted": total_characters,
        "extraction_methods": methods,
        "document_types": document_types,
        "latest_extraction": rows[-1]['timestamp'] if rows else None
    }


@app.get("/", response_model=Dict[str, Any])
async def root() -> Dict[str, Any]:
    """Root endpoint providing API information and available endpoints.
    
    Returns:
        Dict[str, Any]: API information including version, available endpoints,
                        and service URLs.
    
    Raises:
        HTTPException: Not used for normal failures; errors return 200 with success False in body.
    """
    try:
        logging.debug("Root endpoint accessed")
        response = {
            # "message": "Document Text Extractor API",
            "message": "AI Extraction API Service",
            "version": "1.0.0",
            "description": "AI Extraction API Service is a RESTful API that allows you to extract text from PDFs, DOCX, and images. It supports template-based structured data extraction.",
            "endpoints": {
                "extract_text": "/extract-text",
                "extract_template": "/extract-template",
                "extract_summary": "/extract-summary",
                "batch": {
                    "extract_text": "/batch/extract-text/{jobid}",
                    "extract_template": "/batch/extract-template/{jobid}",
                    "extract_summary": "/batch/extract-summary/{jobid}",
                    "process_folder": "/batch/process-folder"
                },
                "health": "/health",
                "metrics": "/metrics",
                "templates": {
                    "list": "/templates",
                    "get": "/templates/{template_id}"
                }
            },
            "api_docs": f"http://localhost:{FASTAPI_PORT}/docs"
        }
        logging.debug("Root endpoint response generated successfully")
        response["success"] = True
        return response
    except Exception as e:
        logging.error(f"Unexpected error in root endpoint: {str(e)}", exc_info=True)
        error_type = "ROOT_ENDPOINT_ERROR"
        error_detail = str(e).lower()
        
        if "import" in error_detail or "module" in error_detail:
            error_type = "MISSING_DEPENDENCY"
            detail_msg = f"{error_type}: A required Python module or dependency is missing. Error: {str(e)}. Please ensure all dependencies are installed. This is a server configuration issue."
        elif "configuration" in error_detail or "config" in error_detail:
            error_type = "CONFIGURATION_ERROR"
            detail_msg = f"{error_type}: Server configuration error detected. Error: {str(e)}. Please check environment variables and configuration files."
        else:
            detail_msg = f"{error_type}: An unexpected error occurred while generating API information. Error: {str(e)}. Please try again later or contact support if the issue persists."
        
        return {
            "success": False,
            "message": detail_msg,
            "version": None,
            "endpoints": None,
            "api_docs": None,
        }


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Health check endpoint.
    
    Returns system health status and configuration information.
    Validates that required configuration is available.
    
    Returns:
        HealthResponse: Health status with model and endpoint information.
    
    Raises:
        HTTPException: 500 if configuration is invalid or an error occurs.
    """
    try:
        logging.debug("Health check endpoint accessed")
        
        # Validate configuration
        if not MODEL:
            logging.error("Health check failed: MODEL configuration is missing")
            raise HTTPException(
                status_code=500,
                detail="CONFIGURATION_ERROR_MODEL: The AI model configuration (MODEL) is missing or not set in the environment variables. Please check the .env file and ensure MODEL is set to a valid AI model name (e.g., 'gpt-4-vision-preview'). This is a server configuration issue that requires administrator attention."
            )
        
        if not BASE_URL:
            logging.error("Health check failed: BASE_URL configuration is missing")
            raise HTTPException(
                status_code=500,
                detail="CONFIGURATION_ERROR_BASE_URL: The API base URL configuration (BASE_URL) is missing or not set in the environment variables. Please check the .env file and ensure BASE_URL is set to a valid API endpoint URL (e.g., 'http://api.example.com/v1'). This is a server configuration issue that requires administrator attention."
            )
        
        timestamp = datetime.datetime.now().isoformat()
        response = HealthResponse(
            status="healthy",
            model=MODEL,
            endpoint=BASE_URL,
            timestamp=timestamp
        )
        
        logging.debug(f"Health check completed successfully: model={MODEL}, endpoint={BASE_URL}")
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"Unexpected error in health check endpoint: {str(e)}", exc_info=True)
        error_type = "HEALTH_CHECK_ERROR"
        error_detail = str(e).lower()
        
        if "import" in error_detail or "module" in error_detail:
            error_type = "MISSING_DEPENDENCY"
            detail_msg = f"{error_type}: A required Python module or dependency is missing. Error: {str(e)}. Please ensure all dependencies are installed (run: pip install -r requirements.txt). This is a server configuration issue."
        elif "connection" in error_detail or "network" in error_detail:
            error_type = "NETWORK_ERROR"
            detail_msg = f"{error_type}: Network connectivity issue detected during health check. Error: {str(e)}. Please check network configuration and connectivity to external services."
        else:
            detail_msg = f"{error_type}: An unexpected error occurred during health check. Error: {str(e)}. Please check server logs for more details. This may indicate a server configuration or runtime issue."
        
        raise HTTPException(status_code=500, detail=detail_msg)


@app.post("/extract-text", response_model=ExtractionResponse, response_model_exclude_unset=True)
async def extract_text_api(
    file: UploadFile = File(...)
) -> ExtractionResponse:
    # Updated logging format marker
    """Extract text from uploaded document via API.
    
    Performs basic text extraction from documents without structured data extraction.
    For structured data extraction, use /extract-template endpoint instead.
    Uses hybrid extraction strategies for optimal accuracy.
    
    Supported formats:
        - PDF: Native text extraction + AI OCR for scanned pages
        - DOCX: Native extraction + AI OCR for embedded images
        - Images: JPG, JPEG, PNG, BMP, GIF, WEBP, TIF, TIFF - AI OCR
    
    Args:
        file: Uploaded file to process. Must have a valid filename and extension.
        
    Returns:
        ExtractionResponse: Extracted text with accuracy score and metadata.
                           Does not include structured_data, document_type, or
                           template_detection_confidence fields.
        Operational failures (invalid file, size, extraction errors) return HTTP 200
        with success=False and message set; callers must check success.
                           
    Raises:
        HTTPException: Only for unexpected cases outside the normal response model
                      (should not occur for standard validation/extraction paths).
    """
    start_time = time.time()
    logging.info(f"Starting text extraction request for file: {file.filename if file and file.filename else 'unknown'}")
    
    try:
        allowed_extensions = ['pdf', 'docx', 'jpg', 'jpeg', 'png', 'bmp', 'gif', 'webp', 'tif', 'tiff']
        
        # Validate filename
        if not file.filename:
            logging.warning("Text extraction request rejected: missing filename")
            return _extraction_failure_response(
                None,
                "FILENAME_REQUIRED: The uploaded file must have a filename. Please ensure your file upload includes a valid filename. This is required to determine the file type and process the document correctly.",
            )
        
        # Validate filename length and characters
        if len(file.filename) > 255:
            logging.warning(f"Text extraction request rejected: filename too long ({len(file.filename)} characters)")
            return _extraction_failure_response(
                file.filename,
                f"FILENAME_TOO_LONG: The filename '{file.filename[:50]}...' is too long (maximum 255 characters). Please rename the file to a shorter name and try again.",
            )
        
        # Check for invalid characters in filename
        invalid_chars = ['<', '>', ':', '"', '|', '?', '*', '\\', '/']
        if any(char in file.filename for char in invalid_chars):
            logging.warning(f"Text extraction request rejected: invalid characters in filename: {file.filename}")
            return _extraction_failure_response(
                file.filename,
                f"INVALID_FILENAME_CHARACTERS: The filename '{file.filename}' contains invalid characters ({', '.join(invalid_chars)}). Please rename the file to remove these characters and try again.",
            )
            
        # Safely extract file extension
        filename_parts = file.filename.rsplit('.', 1)
        if len(filename_parts) < 2:
            logging.warning(f"Text extraction request rejected: file has no extension for file: {file.filename}")
            return _extraction_failure_response(
                file.filename,
                f"FILE_EXTENSION_MISSING: The file '{file.filename}' does not have a file extension. Please ensure your file has an extension (e.g., .pdf, .docx, .jpg). Supported formats: {', '.join(allowed_extensions)}. If your file has an extension, make sure it's not hidden or truncated.",
            )
        file_ext = filename_parts[-1].lower()
        logging.debug(f"Detected file extension: {file_ext} for file: {file.filename}")
        
        if file_ext not in allowed_extensions:
            logging.warning(f"Text extraction request rejected: unsupported file type '{file_ext}' for file: {file.filename}")
            return _extraction_failure_response(
                file.filename,
                f"UNSUPPORTED_FILE_TYPE: The file type '{file_ext}' is not supported. Supported file formats are: {', '.join(allowed_extensions)}. Please convert your file to one of these formats or upload a file with a supported extension. Note: File extensions are case-insensitive (e.g., .PDF, .pdf, .Pdf are all accepted).",
            )
        
        # Validate file size
        max_file_size = MAX_FILE_SIZE_MB * 1024 * 1024
        try:
            file.file.seek(0, 2)  # Seek to end
            file_size = file.file.tell()
            file.file.seek(0)  # Reset to beginning
        except (IOError, OSError) as e:
            logging.error(f"Error reading file size for {file.filename}: {str(e)}", exc_info=True)
            error_type = "FILE_READ_ERROR"
            if "Permission denied" in str(e).lower() or "access denied" in str(e).lower():
                error_type = "FILE_PERMISSION_DENIED"
                detail_msg = f"{error_type}: Cannot read the file '{file.filename}' due to permission restrictions. Please ensure the file is not locked by another application, is not read-only, and you have proper access permissions."
            elif "No such file" in str(e).lower() or "file not found" in str(e).lower():
                error_type = "FILE_NOT_FOUND"
                detail_msg = f"{error_type}: The file '{file.filename}' could not be found or accessed. Please verify the file exists and is accessible."
            elif "corrupt" in str(e).lower() or "invalid" in str(e).lower():
                error_type = "FILE_CORRUPTED"
                detail_msg = f"{error_type}: The file '{file.filename}' appears to be corrupted or invalid. Please verify the file integrity and try uploading again. If the problem persists, try re-saving or re-exporting the file from its source application."
            else:
                detail_msg = f"{error_type}: Unable to read the file '{file.filename}'. Error: {str(e)}. Please ensure the file is valid, not corrupted, and try again. If the issue persists, try re-uploading the file."
            return _extraction_failure_response(file.filename, detail_msg)
        
        if file_size <= 0:
            logging.warning(f"Text extraction request rejected: empty file for {file.filename}")
            return _extraction_failure_response(
                file.filename,
                f"EMPTY_FILE: The file '{file.filename}' is empty (0 bytes). Please upload a file that contains content. Empty files cannot be processed for text extraction.",
            )
        
        if file_size > max_file_size:
            file_size_mb = file_size / (1024*1024)
            logging.warning(f"Text extraction request rejected: file too large ({file_size_mb:.1f}MB) for file: {file.filename}")
            return _extraction_failure_response(
                file.filename,
                f"FILE_TOO_LARGE: The file '{file.filename}' is {file_size_mb:.1f}MB, which exceeds the maximum allowed size of {MAX_FILE_SIZE_MB}MB. Please compress the file, split it into smaller files, or use a file with less content. For PDFs, consider reducing image quality or removing unnecessary pages. For images, consider resizing or compressing before upload.",
            )
        
        logging.info(f"File validation passed for {file.filename} ({file_size / (1024*1024):.2f}MB, type: {file_ext})")
        
        # Create temporary directory and file
        try:
            temp_dir = tempfile.mkdtemp()
            # Sanitize filename to prevent path traversal
            safe_filename = os.path.basename(file.filename) if file.filename else "uploaded_file"
            temp_file_path = os.path.join(temp_dir, safe_filename)
            
            # Write file to temporary location
            try:
                with open(temp_file_path, 'wb') as buffer:
                    shutil.copyfileobj(file.file, buffer)
                logging.debug(f"File saved to temporary location: {temp_file_path}")
            except (IOError, OSError) as e:
                logging.error(f"Error writing file to temporary location for {file.filename}: {str(e)}", exc_info=True)
                try:
                    shutil.rmtree(temp_dir)
                except Exception:
                    pass
                return _extraction_failure_response(
                    file.filename,
                    f"Error saving uploaded file: {str(e)}. Please try again.",
                )
        except (OSError, PermissionError) as e:
            logging.error(f"Error creating temporary directory for {file.filename}: {str(e)}", exc_info=True)
            return _extraction_failure_response(
                file.filename,
                f"Error creating temporary storage: {str(e)}. Please try again.",
            )
        
        try:
            logging.info(f"Starting text extraction using {file_ext.upper()} processor for file: {file.filename}")
            loop = asyncio.get_running_loop()
            data = await loop.run_in_executor(
                _batch_executor,
                lambda: _sync_extract_text(temp_file_path, file_ext, file.filename or "uploaded_file")
            )
            result = data["result"]
            accuracy = data["accuracy"]
            method = data["method"]
            extraction_time = data["extraction_time"]
            logging.debug(f"Extraction completed: method={method}, accuracy={accuracy:.1f}%, time={extraction_time:.2f}s")
            
            # Treat AI/OCR error responses as extraction failure
            if is_extraction_error(result):
                reason = parse_extraction_error_reason(result)
                total_time_taken = time.time() - start_time
                log_extraction_details(
                    filename=file.filename,
                    method=method or "Error",
                    extraction_time=extraction_time,
                    total_time=total_time_taken,
                    accuracy_score=accuracy,
                    char_count=0,
                    word_count=0,
                    document_type=None,
                    document_type_detection_time=0.0,
                    document_type_detection_confidence=None,
                    error_message=f"Extraction failed: {reason}",
                    summarization_time=0.0,
                    endpoint="/extract-text"
                )
                cleanup_file(temp_file_path)
                try:
                    shutil.rmtree(temp_dir)
                except (OSError, PermissionError) as e:
                    logging.warning(f"Could not remove temp directory {temp_dir}: {str(e)}")
                return ExtractionResponse(
                    success=False,
                    filename=file.filename,
                    text=result,
                    accuracy=accuracy,
                    timestamp=datetime.datetime.now().isoformat(),
                    message=f"Extraction failed: {reason}",
                    extractiontimetaken=extraction_time,
                    totaltimetaken=total_time_taken,
                )
            
            word_count = len(re.findall(r'\w+', result)) if result else 0
            char_count = len(result) if result else 0
            
            # Calculate total time
            total_time_taken = time.time() - start_time
            
            logging.info(
                f"Text extraction completed successfully for {file.filename}: "
                f"method={method}, accuracy={accuracy:.1f}%, "
                f"chars={char_count}, words={word_count}, "
                f"extraction_time={extraction_time:.2f}s, total_time={total_time_taken:.2f}s"
            )
            
            log_extraction_details(
                filename=file.filename,
                method=method,
                extraction_time=extraction_time,
                total_time=total_time_taken,
                accuracy_score=accuracy,
                char_count=char_count,
                word_count=word_count,
                document_type=None,
                document_type_detection_time=0.0,
                document_type_detection_confidence=None,
                error_message=None,
                summarization_time=0.0,
                endpoint="/extract-text"
            )
            
            cleanup_file(temp_file_path)
            try:
                shutil.rmtree(temp_dir)
            except (OSError, PermissionError) as e:
                logging.warning(f"Could not remove temp directory {temp_dir}: {str(e)}")
            
            logging.debug(f"Cleanup completed for {file.filename}")
            
            return ExtractionResponse(
                success=True,
                filename=file.filename,
                text=result,
                accuracy=accuracy,
                timestamp=datetime.datetime.now().isoformat(),
                message="Extraction completed successfully",
                extractiontimetaken=extraction_time,
                totaltimetaken=total_time_taken,
            )
            
        except FileNotFoundError as e:
            logging.error(f"File not found during extraction for {file.filename if file and file.filename else 'unknown'}: {str(e)}", exc_info=True)
            cleanup_file(temp_file_path)
            try:
                shutil.rmtree(temp_dir)
            except (OSError, PermissionError) as cleanup_error:
                logging.warning(f"Could not remove temp directory {temp_dir}: {str(cleanup_error)}")
            
            total_time_taken = time.time() - start_time if 'start_time' in locals() else 0.0
            error_message = f"File not found: {str(e)}"
            
            log_extraction_details(
                filename=file.filename if file and file.filename else "unknown",
                method="Error",
                extraction_time=0.0,
                total_time=total_time_taken,
                accuracy_score=0.0,
                char_count=0,
                word_count=0,
                document_type=None,
                document_type_detection_time=0.0,
                document_type_detection_confidence=None,
                error_message=error_message,
                summarization_time=0.0,
                endpoint="/extract-text"
            )
            
            return _extraction_failure_response(
                file.filename if file and file.filename else None,
                f"FILE_NOT_FOUND: The temporary file for '{file.filename if file and file.filename else 'unknown'}' was not found during processing. This may indicate the file was deleted or moved during processing. Please try uploading the file again.",
            )
        except PermissionError as e:
            logging.error(f"Permission denied during extraction for {file.filename if file and file.filename else 'unknown'}: {str(e)}", exc_info=True)
            cleanup_file(temp_file_path)
            try:
                shutil.rmtree(temp_dir)
            except (OSError, PermissionError) as cleanup_error:
                logging.warning(f"Could not remove temp directory {temp_dir}: {str(cleanup_error)}")
            
            total_time_taken = time.time() - start_time if 'start_time' in locals() else 0.0
            error_message = f"Permission denied: {str(e)}"
            
            log_extraction_details(
                filename=file.filename if file and file.filename else "unknown",
                method="Error",
                extraction_time=0.0,
                total_time=total_time_taken,
                accuracy_score=0.0,
                char_count=0,
                word_count=0,
                document_type=None,
                document_type_detection_time=0.0,
                document_type_detection_confidence=None,
                error_message=error_message,
                summarization_time=0.0,
                endpoint="/extract-text"
            )
            
            return _extraction_failure_response(
                file.filename if file and file.filename else None,
                f"PERMISSION_DENIED: Cannot access the file '{file.filename if file and file.filename else 'unknown'}' due to permission restrictions. Please ensure the file is not locked by another application and try again.",
            )
        except ValueError as e:
            logging.error(f"Invalid file format during extraction for {file.filename if file and file.filename else 'unknown'}: {str(e)}", exc_info=True)
            cleanup_file(temp_file_path)
            try:
                shutil.rmtree(temp_dir)
            except (OSError, PermissionError) as cleanup_error:
                logging.warning(f"Could not remove temp directory {temp_dir}: {str(cleanup_error)}")
            
            total_time_taken = time.time() - start_time if 'start_time' in locals() else 0.0
            error_message = f"Invalid file format: {str(e)}"
            
            log_extraction_details(
                filename=file.filename if file and file.filename else "unknown",
                method="Error",
                extraction_time=0.0,
                total_time=total_time_taken,
                accuracy_score=0.0,
                char_count=0,
                word_count=0,
                document_type=None,
                document_type_detection_time=0.0,
                document_type_detection_confidence=None,
                error_message=error_message,
                summarization_time=0.0,
                endpoint="/extract-text"
            )
            
            return _extraction_failure_response(
                file.filename if file and file.filename else None,
                f"INVALID_FILE_FORMAT: The file '{file.filename if file and file.filename else 'unknown'}' appears to be corrupted, invalid, or in an unsupported format. Error: {str(e)}. Please verify the file is not corrupted, is a valid {file_ext if 'file_ext' in locals() else 'document'} file, and try uploading again. If the file was converted from another format, try re-saving it from the original application.",
            )
        except Exception as e:
            logging.error(f"Error during text extraction for {file.filename if file and file.filename else 'unknown'}: {str(e)}", exc_info=True)
            cleanup_file(temp_file_path)
            try:
                shutil.rmtree(temp_dir)
            except (OSError, PermissionError) as cleanup_error:
                logging.warning(f"Could not remove temp directory {temp_dir}: {str(cleanup_error)}")
            
            # Calculate total time even for errors
            total_time_taken = time.time() - start_time if 'start_time' in locals() else 0.0
            error_message = f"Error processing file: {str(e)}"
            
            # Determine specific error type
            error_type = "EXTRACTION_ERROR"
            error_detail = str(e).lower()
            
            if "corrupt" in error_detail or "invalid" in error_detail or "malformed" in error_detail:
                error_type = "CORRUPTED_FILE"
                detail_msg = f"{error_type}: The file '{file.filename if file and file.filename else 'unknown'}' appears to be corrupted or malformed. Error: {str(e)}. Please verify the file integrity, try re-saving it from the source application, or upload a different copy of the file."
            elif "timeout" in error_detail or "timed out" in error_detail:
                error_type = "EXTRACTION_TIMEOUT"
                detail_msg = f"{error_type}: Text extraction timed out while processing '{file.filename if file and file.filename else 'unknown'}'. The file may be too complex or large. Please try a smaller file or contact support if the issue persists."
            elif "memory" in error_detail or "out of memory" in error_detail:
                error_type = "INSUFFICIENT_MEMORY"
                detail_msg = f"{error_type}: The server ran out of memory while processing '{file.filename if file and file.filename else 'unknown'}'. The file may be too large or complex. Please try a smaller file or split the document into smaller parts."
            elif "not supported" in error_detail or "unsupported" in error_detail:
                error_type = "UNSUPPORTED_FILE_CONTENT"
                detail_msg = f"{error_type}: The file '{file.filename if file and file.filename else 'unknown'}' contains content that is not supported. Error: {str(e)}. Please ensure the file is a standard {file_ext if 'file_ext' in locals() else 'document'} file without special encryption or features."
            elif "incorrect password" in error_detail or "password error" in error_detail:
                fn = file.filename if file and file.filename else "unknown"
                detail_msg = (
                    f"PDF_PASSWORD_REQUIRED: The file '{fn}' is password-protected or requires a password to open. "
                    "Please remove the PDF password or upload an unencrypted copy and try again."
                )
            else:
                detail_msg = f"{error_type}: Failed to extract text from file '{file.filename if file and file.filename else 'unknown'}'. Error: {str(e)}. Please check the file format, ensure it's not corrupted, and try again. If the problem persists, the file may contain unsupported content or features."
            
            # Log error details
            log_extraction_details(
                filename=file.filename if file and file.filename else "unknown",
                method="Error",
                extraction_time=0.0,
                total_time=total_time_taken,
                accuracy_score=0.0,
                char_count=0,
                word_count=0,
                document_type=None,
                document_type_detection_time=0.0,
                document_type_detection_confidence=None,
                error_message=error_message,
                summarization_time=0.0,
                endpoint="/extract-text"
            )
            
            return _extraction_failure_response(file.filename if file and file.filename else None, detail_msg)
    
    except (IOError, OSError) as e:
        # File system errors
        logging.error(f"File system error in text extraction endpoint for {file.filename if file and file.filename else 'unknown'}: {str(e)}", exc_info=True)
        total_time_taken = time.time() - start_time if 'start_time' in locals() else 0.0
        error_message = f"File system error: {str(e)}"
        
        error_type = "FILE_SYSTEM_ERROR"
        error_detail = str(e).lower()
        
        if "no space left" in error_detail or "disk full" in error_detail:
            error_type = "DISK_FULL"
            detail_msg = f"{error_type}: The server's disk storage is full. Cannot process the file '{file.filename if file and file.filename else 'unknown'}'. Please contact the system administrator or try again later."
        elif "permission denied" in error_detail or "access denied" in error_detail:
            error_type = "FILE_SYSTEM_PERMISSION_DENIED"
            detail_msg = f"{error_type}: Cannot access files due to permission restrictions. Error: {str(e)}. Please contact the system administrator to fix file system permissions."
        elif "read-only" in error_detail or "readonly" in error_detail:
            error_type = "READ_ONLY_FILE_SYSTEM"
            detail_msg = f"{error_type}: The file system is read-only. Cannot write temporary files needed for processing. Please contact the system administrator."
        else:
            detail_msg = f"{error_type}: A file system error occurred while processing '{file.filename if file and file.filename else 'unknown'}'. Error: {str(e)}. This may be due to disk issues, permission problems, or file system errors. Please try again later or contact support if the issue persists."
        
        log_extraction_details(
            filename=file.filename if file and file.filename else "unknown",
            method="Error",
            extraction_time=0.0,
            total_time=total_time_taken,
            accuracy_score=0.0,
            char_count=0,
            word_count=0,
            document_type=None,
            document_type_detection_time=0.0,
            error_message=error_message,
            summarization_time=0.0
        )
        
        return _extraction_failure_response(file.filename if file and file.filename else None, detail_msg)
    except MemoryError as e:
        # Memory errors
        logging.error(f"Memory error in text extraction endpoint for {file.filename if file and file.filename else 'unknown'}: {str(e)}", exc_info=True)
        total_time_taken = time.time() - start_time if 'start_time' in locals() else 0.0
        error_message = f"Memory error: {str(e)}"
        
        log_extraction_details(
            filename=file.filename if file and file.filename else "unknown",
            method="Error",
            extraction_time=0.0,
            total_time=total_time_taken,
            accuracy_score=0.0,
            char_count=0,
            word_count=0,
            document_type=None,
            document_type_detection_time=0.0,
            error_message=error_message,
            summarization_time=0.0
        )
        
        return _extraction_failure_response(
            file.filename if file and file.filename else None,
            f"INSUFFICIENT_MEMORY: The file '{file.filename if file and file.filename else 'unknown'}' is too large or complex to process with the available server memory. Please try: (1) Uploading a smaller file, (2) Splitting the document into smaller parts, (3) Reducing image quality or resolution in the file, or (4) Contacting support for assistance with large file processing.",
        )
    except Exception as e:
        # Catch-all for any other unexpected errors
        logging.error(f"Unexpected error in text extraction endpoint for {file.filename if file and file.filename else 'unknown'}: {str(e)}", exc_info=True)
        total_time_taken = time.time() - start_time if 'start_time' in locals() else 0.0
        error_message = f"Unexpected error: {type(e).__name__}: {str(e)}"
        
        log_extraction_details(
            filename=file.filename if file and file.filename else "unknown",
            method="Error",
            extraction_time=0.0,
            total_time=total_time_taken,
            accuracy_score=0.0,
            char_count=0,
            word_count=0,
            document_type=None,
            document_type_detection_time=0.0,
            error_message=error_message,
            summarization_time=0.0
        )
        
        return _extraction_failure_response(
            file.filename if file and file.filename else None,
            f"INTERNAL_SERVER_ERROR: An unexpected error occurred while processing '{file.filename if file and file.filename else 'unknown'}'. Error type: {type(e).__name__}, Error: {str(e)}. Please try again later. If the problem persists, please contact support with the error details and file information.",
        )


@app.post("/extract-template", response_model=ExtractionResponse, response_model_exclude_unset=True)
async def extract_template_api(
    file: UploadFile = File(...),
    document_type: Optional[str] = None,
    auth_token: str = Depends(get_validated_auth_token),
) -> ExtractionResponse:
    """Extract structured data from uploaded document based on templates.
    
    Extracts text and structured key-value pairs using template-based
    or dynamic extraction. If document_type is provided, uses that template
    directly; otherwise detects the document type automatically.
    
    **Authentication (same as batch `/batch/extract-template/{jobid}`):**
    Send header ``Authorization: Bearer <JWT>``. The token is validated and used
    to load/reload templates from the document-metadata service before extraction.
    
    Supported formats:
        - PDF, DOCX, JPG, JPEG, PNG, BMP, GIF, WEBP, TIF, TIFF
    
    Args:
        file: Uploaded file to process. Must have a valid filename and extension.
        document_type: Optional document type name. If provided, skips detection
                      and uses this type directly. Must match an existing template.
    
    Returns:
        ExtractionResponse: Extracted text with structured data based on template.
                          Includes document_type and template_detection_confidence.
        Operational failures return HTTP 200 with success=False and message set.
                          
    Raises:
        HTTPException: 401 if authentication fails (via dependency).
    """
    start_time = time.time()
    logging.info(f"Starting template-based extraction request for file: {file.filename if file and file.filename else 'unknown'}, document_type: {document_type if document_type else 'auto-detect'}")
    
    try:
        try:
            load_templates(auth_token=auth_token)
        except Exception as e:
            logging.error(
                f"Failed to reload templates before extract-template: {str(e)}",
                exc_info=True,
            )
        allowed_extensions = ['pdf', 'docx', 'jpg', 'jpeg', 'png', 'bmp', 'gif', 'webp', 'tif', 'tiff']
        
        # Validate filename
        if not file.filename:
            logging.warning("Extract-template request rejected: missing filename")
            return _extraction_failure_response(
                None,
                "FILENAME_REQUIRED: The uploaded file must have a filename for template-based extraction. Please ensure your file upload includes a valid filename. This is required to determine the file type and process the document correctly.",
            )
        
        # Validate filename length and characters
        if len(file.filename) > 255:
            logging.warning(f"Extract-template request rejected: filename too long ({len(file.filename)} characters)")
            return _extraction_failure_response(
                file.filename,
                f"FILENAME_TOO_LONG: The filename '{file.filename[:50]}...' is too long (maximum 255 characters). Please rename the file to a shorter name and try again.",
            )
        
        # Check for invalid characters in filename
        invalid_chars = ['<', '>', ':', '"', '|', '?', '*', '\\', '/']
        if any(char in file.filename for char in invalid_chars):
            logging.warning(f"Extract-template request rejected: invalid characters in filename: {file.filename}")
            return _extraction_failure_response(
                file.filename,
                f"INVALID_FILENAME_CHARACTERS: The filename '{file.filename}' contains invalid characters ({', '.join(invalid_chars)}). Please rename the file to remove these characters and try again.",
            )
        
        # Safely extract file extension
        filename_parts = file.filename.rsplit('.', 1)
        if len(filename_parts) < 2:
            logging.warning(f"Extract-template request rejected: file has no extension for file: {file.filename}")
            return _extraction_failure_response(
                file.filename,
                f"FILE_EXTENSION_MISSING: The file '{file.filename}' does not have a file extension. Please ensure your file has an extension (e.g., .pdf, .docx, .jpg). Supported formats: {', '.join(allowed_extensions)}. If your file has an extension, make sure it's not hidden or truncated.",
            )
        file_ext = filename_parts[-1].lower()
        logging.debug(f"Detected file extension: {file_ext} for file: {file.filename}")
        
        if file_ext not in allowed_extensions:
            logging.warning(f"Extract-template request rejected: unsupported file type '{file_ext}' for file: {file.filename}")
            return _extraction_failure_response(
                file.filename,
                f"UNSUPPORTED_FILE_TYPE: The file type '{file_ext}' is not supported for template extraction. Supported file formats are: {', '.join(allowed_extensions)}. Please convert your file to one of these formats or upload a file with a supported extension. Note: File extensions are case-insensitive (e.g., .PDF, .pdf, .Pdf are all accepted).",
            )
        
        # Validate document_type if provided (run in executor to avoid blocking event loop)
        if document_type:
            if not isinstance(document_type, str) or not document_type.strip():
                logging.warning(f"Extract-template request rejected: invalid document_type parameter: {document_type}")
                return _extraction_failure_response(
                    file.filename,
                    f"INVALID_DOCUMENT_TYPE_PARAMETER: The document_type parameter must be a non-empty string. Received: {type(document_type).__name__}. Please provide a valid document type name (e.g., 'invoice', 'prescription'). Use GET /templates to see all available document types.",
                )
            
            loop = asyncio.get_running_loop()
            try:
                document_type = await loop.run_in_executor(
                    _batch_executor,
                    lambda dt=document_type, tok=auth_token: _sync_validate_document_type(dt, tok)
                )
                logging.info(f"Using specified document_type: {document_type} for file: {file.filename}")
            except ValueError as e:
                if str(e) == "TEMPLATES_UNAVAILABLE":
                    logging.warning("No templates available for document type validation")
                    return _extraction_failure_response(
                        file.filename,
                        "TEMPLATES_UNAVAILABLE: Document templates are currently unavailable. The template service may be temporarily unavailable or not configured. Please try again later or contact support. You can still use template extraction without specifying document_type to use automatic detection.",
                    )
                if len(e.args) >= 2 and e.args[0] == "INVALID_DOCUMENT_TYPE":
                    available_types = e.args[1]
                    logging.warning(f"Extract-template request rejected: invalid document_type '{document_type}' for file: {file.filename}")
                    available_list = ", ".join(available_types[:10])
                    more_info = f" (and {len(available_types) - 10} more)" if len(available_types) > 10 else ""
                    return _extraction_failure_response(
                        file.filename,
                        f"INVALID_DOCUMENT_TYPE: The document type '{document_type}' is not recognized. Available template types: {available_list}{more_info}. Use GET /templates to see all available templates with their exact names. Note: Document type names are case-insensitive and should match exactly (e.g., 'invoice', not 'Invoice' or 'invoices').",
                    )
                logging.error(f"Error validating document_type '{document_type}': {str(e)}", exc_info=True)
                return _extraction_failure_response(file.filename, f"TEMPLATE_VALIDATION_ERROR: {str(e)}")
            except Exception as e:
                logging.error(f"Error validating document_type '{document_type}': {str(e)}", exc_info=True)
                error_type = "TEMPLATE_VALIDATION_ERROR"
                error_detail = str(e).lower()
                if "connection" in error_detail or "timeout" in error_detail:
                    error_type = "TEMPLATE_SERVICE_UNAVAILABLE"
                    detail_msg = f"{error_type}: Cannot validate document type '{document_type}' because the template service is unavailable. Error: {str(e)}. Please try again later or use automatic document type detection by omitting the document_type parameter."
                else:
                    detail_msg = f"{error_type}: Failed to validate document type '{document_type}'. Error: {str(e)}. Please verify the document type name is correct and try again. Use GET /templates to see all available document types."
                return _extraction_failure_response(file.filename, detail_msg)
        
        # Validate file size
        max_file_size = MAX_FILE_SIZE_MB * 1024 * 1024
        try:
            file.file.seek(0, 2)  # Seek to end
            file_size = file.file.tell()
            file.file.seek(0)  # Reset to beginning
        except (IOError, OSError) as e:
            logging.error(f"Error reading file size for {file.filename}: {str(e)}", exc_info=True)
            error_type = "FILE_READ_ERROR"
            if "Permission denied" in str(e).lower() or "access denied" in str(e).lower():
                error_type = "FILE_PERMISSION_DENIED"
                detail_msg = f"{error_type}: Cannot read the file '{file.filename}' due to permission restrictions. Please ensure the file is not locked by another application, is not read-only, and you have proper access permissions."
            elif "No such file" in str(e).lower() or "file not found" in str(e).lower():
                error_type = "FILE_NOT_FOUND"
                detail_msg = f"{error_type}: The file '{file.filename}' could not be found or accessed. Please verify the file exists and is accessible."
            elif "corrupt" in str(e).lower() or "invalid" in str(e).lower():
                error_type = "FILE_CORRUPTED"
                detail_msg = f"{error_type}: The file '{file.filename}' appears to be corrupted or invalid. Please verify the file integrity and try uploading again. If the problem persists, try re-saving or re-exporting the file from its source application."
            else:
                detail_msg = f"{error_type}: Unable to read the file '{file.filename}'. Error: {str(e)}. Please ensure the file is valid, not corrupted, and try again. If the issue persists, try re-uploading the file."
            return _extraction_failure_response(file.filename, detail_msg)
        
        if file_size <= 0:
            logging.warning(f"Extract-template request rejected: empty file for {file.filename}")
            return _extraction_failure_response(
                file.filename,
                f"EMPTY_FILE: The file '{file.filename}' is empty (0 bytes). Please upload a file that contains content. Empty files cannot be processed for template-based extraction.",
            )
        
        if file_size > max_file_size:
            file_size_mb = file_size / (1024*1024)
            logging.warning(f"Extract-template request rejected: file too large ({file_size_mb:.1f}MB) for file: {file.filename}")
            return _extraction_failure_response(
                file.filename,
                f"FILE_TOO_LARGE: The file '{file.filename}' is {file_size_mb:.1f}MB, which exceeds the maximum allowed size of {MAX_FILE_SIZE_MB}MB for template extraction. Please compress the file, split it into smaller files, or use a file with less content. For PDFs, consider reducing image quality or removing unnecessary pages. For images, consider resizing or compressing before upload.",
            )
        
        logging.info(f"File validation passed for {file.filename} ({file_size / (1024*1024):.2f}MB, type: {file_ext})")
        
        # Create temporary directory and file
        try:
            temp_dir = tempfile.mkdtemp()
            safe_filename = os.path.basename(file.filename) if file.filename else "uploaded_file"
            temp_file_path = os.path.join(temp_dir, safe_filename)
            
            try:
                with open(temp_file_path, 'wb') as buffer:
                    shutil.copyfileobj(file.file, buffer)
                logging.debug(f"File saved to temporary location: {temp_file_path}")
            except (IOError, OSError) as e:
                logging.error(f"Error writing file to temporary location for {file.filename}: {str(e)}", exc_info=True)
                try:
                    shutil.rmtree(temp_dir)
                except Exception:
                    pass
                return _extraction_failure_response(
                    file.filename,
                    f"Error saving uploaded file: {str(e)}. Please try again.",
                )
        except (OSError, PermissionError) as e:
            logging.error(f"Error creating temporary directory for {file.filename}: {str(e)}", exc_info=True)
            return _extraction_failure_response(
                file.filename,
                f"Error creating temporary storage: {str(e)}. Please try again.",
            )
        
        try:
            # Validate file exists before processing
            if not os.path.exists(temp_file_path):
                logging.error(f"Temporary file not found after upload: {temp_file_path}")
                try:
                    shutil.rmtree(temp_dir)
                except (OSError, PermissionError):
                    pass
                return _extraction_failure_response(
                    file.filename,
                    "FILE_SAVE_FAILED: The uploaded file was not saved correctly to temporary storage. This may indicate a disk space issue, permission problem, or file system error. Please try uploading the file again. If the problem persists, contact support.",
                )
            
            if os.path.getsize(temp_file_path) == 0:
                logging.error(f"Temporary file is empty: {temp_file_path}")
                try:
                    shutil.rmtree(temp_dir)
                except (OSError, PermissionError):
                    pass
                return _extraction_failure_response(
                    file.filename,
                    "EMPTY_FILE_AFTER_UPLOAD: The uploaded file appears to be empty after saving. This may indicate the file upload was incomplete or the file is corrupted. Please verify the source file has content and try uploading again.",
                )
            
            # Perform OCR and template extraction in thread pool
            try:
                loop = asyncio.get_running_loop()
                data = await loop.run_in_executor(
                    _batch_executor,
                    lambda: _sync_extract_template(
                        temp_file_path, file_ext, file.filename or "uploaded_file", document_type, auth_token
                    )
                )
            except FileNotFoundError as e:
                logging.error(f"File not found during processing: {temp_file_path}, error: {str(e)}", exc_info=True)
                cleanup_file(temp_file_path)
                try:
                    shutil.rmtree(temp_dir)
                except (OSError, PermissionError):
                    pass
                return _extraction_failure_response(
                    file.filename,
                    f"FILE_NOT_FOUND_DURING_PROCESSING: The temporary file for '{file.filename}' was not found during processing. Error: {str(e)}. This may indicate the file was deleted or moved during processing. Please try uploading the file again.",
                )
            except PermissionError as e:
                logging.error(f"Permission denied accessing file: {temp_file_path}, error: {str(e)}", exc_info=True)
                cleanup_file(temp_file_path)
                try:
                    shutil.rmtree(temp_dir)
                except (OSError, PermissionError):
                    pass
                return _extraction_failure_response(
                    file.filename,
                    f"FILE_PERMISSION_DENIED: Cannot access the temporary file for '{file.filename}' due to permission restrictions. Error: {str(e)}. This is a server configuration issue. Please contact support.",
                )
            except ValueError as e:
                logging.error(f"Invalid file format or corrupted file: {file.filename}, error: {str(e)}", exc_info=True)
                cleanup_file(temp_file_path)
                try:
                    shutil.rmtree(temp_dir)
                except (OSError, PermissionError):
                    pass
                return _extraction_failure_response(
                    file.filename,
                    f"INVALID_FILE_FORMAT: The file '{file.filename}' appears to be corrupted, invalid, or in an unsupported format. Error: {str(e)}. Please verify the file is a valid {file_ext} file, is not corrupted, and try uploading again. If the file was converted from another format, try re-saving it from the original application.",
                )

            if data.get("no_text_extracted"):
                cleanup_file(temp_file_path)
                try:
                    shutil.rmtree(temp_dir)
                except (OSError, PermissionError):
                    pass
                return _extraction_failure_response(
                    file.filename,
                    f"NO_TEXT_EXTRACTED: No text could be extracted from the document '{file.filename}'. Possible reasons: (1) The document is empty or contains only blank pages, (2) The document is corrupted or damaged, (3) The document contains only images without any readable text, (4) The document format is not properly supported. For image-only documents, ensure the images contain readable text. For PDFs, verify the file is not corrupted and contains text layers or readable images.",
                )

            result = data["result"]
            accuracy = data["accuracy"]
            method = data["method"]
            extraction_time = data["extraction_time"]
            document_type = data["document_type"]
            structured_data = data["structured_data"]
            template_confidence = data["template_confidence"]
            document_type_detection_time = data["document_type_detection_time"]
            error_message = data["error_message"]
            validation_passed = data["validation_passed"]
            missing_required_keys = data["missing_required_keys"]
            validation_details = data["validation_details"]

            # Treat AI/OCR error responses as extraction failure
            if is_extraction_error(result):
                reason = parse_extraction_error_reason(result)
                total_time_taken = time.time() - start_time
                log_extraction_details(
                    filename=file.filename,
                    method=method or "Error",
                    extraction_time=extraction_time,
                    total_time=total_time_taken,
                    accuracy_score=accuracy,
                    char_count=0,
                    word_count=0,
                    document_type=None,
                    document_type_detection_time=0.0,
                    document_type_detection_confidence=None,
                    error_message=f"Template extraction failed: {reason}",
                    summarization_time=0.0,
                    endpoint="/extract-template"
                )
                cleanup_file(temp_file_path)
                try:
                    shutil.rmtree(temp_dir)
                except (OSError, PermissionError) as e:
                    logging.warning(f"Could not remove temp directory {temp_dir}: {str(e)}")
                return ExtractionResponse(
                    success=False,
                    filename=file.filename,
                    text=result,
                    accuracy=accuracy,
                    timestamp=datetime.datetime.now().isoformat(),
                    message=f"Template extraction failed: {reason}",
                    document_type="others",
                    structured_data={},
                    template_detection_confidence=0.0,
                    validation_passed=None,
                    missing_required_keys=None,
                    validation_details=None
                )
            
            word_count = len(re.findall(r'\w+', result)) if result else 0
            char_count = len(result) if result else 0
            
            # Calculate total time (extraction + detection + mapping)
            total_time_taken = time.time() - start_time
            
            # Update message to include validation status if validation was performed
            message = "Template extraction completed successfully"
            if validation_passed is not None:
                if validation_passed:
                    message = "Template extraction completed successfully. All required keys are mapped."
                else:
                    message = (
                        f"Template extraction completed, but {len(missing_required_keys) if missing_required_keys else 0} "
                        f"required key(s) are missing: {', '.join(missing_required_keys) if missing_required_keys else 'N/A'}"
                    )
            
            log_extraction_details(
                filename=file.filename,
                method=method,
                extraction_time=extraction_time,
                total_time=total_time_taken,
                accuracy_score=accuracy,
                char_count=char_count,
                word_count=word_count,
                document_type=document_type,
                document_type_detection_time=document_type_detection_time,
                document_type_detection_confidence=template_confidence,
                error_message=error_message,
                summarization_time=0.0,
                endpoint="/extract-template"
            )
            
            cleanup_file(temp_file_path)
            try:
                shutil.rmtree(temp_dir)
            except (OSError, PermissionError) as e:
                logging.warning(f"Could not remove temp directory {temp_dir}: {str(e)}")
            
            total_time = total_time_taken
            
            return ExtractionResponse(
                success=True,
                filename=file.filename,
                text=result,
                accuracy=accuracy,
                timestamp=datetime.datetime.now().isoformat(),
                message=message,
                document_type=document_type,
                structured_data=structured_data,
                template_detection_confidence=template_confidence,
                validation_passed=validation_passed,
                missing_required_keys=missing_required_keys,
                validation_details=validation_details
            )
            
        except FileNotFoundError as e:
            logging.error(f"File not found during template extraction for {file.filename if file and file.filename else 'unknown'}: {str(e)}", exc_info=True)
            cleanup_file(temp_file_path)
            try:
                shutil.rmtree(temp_dir)
            except (OSError, PermissionError) as cleanup_error:
                logging.warning(f"Could not remove temp directory {temp_dir}: {str(cleanup_error)}")
            
            total_time_taken = time.time() - start_time if 'start_time' in locals() else 0.0
            error_message = f"File not found: {str(e)}"
            
            log_extraction_details(
                filename=file.filename if file and file.filename else "unknown",
                method="Error",
                extraction_time=0.0,
                total_time=total_time_taken,
                accuracy_score=0.0,
                char_count=0,
                word_count=0,
                document_type=None,
                document_type_detection_time=0.0,
                document_type_detection_confidence=None,
                error_message=error_message,
                summarization_time=0.0,
                endpoint="/extract-template"
            )
            
            return _extraction_failure_response(
                file.filename if file and file.filename else None,
                f"FILE_NOT_FOUND: The temporary file for '{file.filename if file and file.filename else 'unknown'}' was not found during template extraction processing. Error: {str(e)}. This may indicate the file was deleted or moved during processing. Please try uploading the file again.",
            )
        except PermissionError as e:
            logging.error(f"Permission denied during template extraction for {file.filename if file and file.filename else 'unknown'}: {str(e)}", exc_info=True)
            cleanup_file(temp_file_path)
            try:
                shutil.rmtree(temp_dir)
            except (OSError, PermissionError) as cleanup_error:
                logging.warning(f"Could not remove temp directory {temp_dir}: {str(cleanup_error)}")
            
            total_time_taken = time.time() - start_time if 'start_time' in locals() else 0.0
            error_message = f"Permission denied: {str(e)}"
            
            log_extraction_details(
                filename=file.filename if file and file.filename else "unknown",
                method="Error",
                extraction_time=0.0,
                total_time=total_time_taken,
                accuracy_score=0.0,
                char_count=0,
                word_count=0,
                document_type=None,
                document_type_detection_time=0.0,
                document_type_detection_confidence=None,
                error_message=error_message,
                summarization_time=0.0,
                endpoint="/extract-template"
            )
            
            return _extraction_failure_response(
                file.filename if file and file.filename else None,
                f"PERMISSION_DENIED: Cannot access the file '{file.filename if file and file.filename else 'unknown'}' due to permission restrictions during template extraction. Error: {str(e)}. Please ensure the file is not locked by another application and try again.",
            )
        except ValueError as e:
            logging.error(f"Invalid file format during template extraction for {file.filename if file and file.filename else 'unknown'}: {str(e)}", exc_info=True)
            cleanup_file(temp_file_path)
            try:
                shutil.rmtree(temp_dir)
            except (OSError, PermissionError) as cleanup_error:
                logging.warning(f"Could not remove temp directory {temp_dir}: {str(cleanup_error)}")
            
            total_time_taken = time.time() - start_time if 'start_time' in locals() else 0.0
            error_message = f"Invalid file format: {str(e)}"
            
            log_extraction_details(
                filename=file.filename if file and file.filename else "unknown",
                method="Error",
                extraction_time=0.0,
                total_time=total_time_taken,
                accuracy_score=0.0,
                char_count=0,
                word_count=0,
                document_type=None,
                document_type_detection_time=0.0,
                document_type_detection_confidence=None,
                error_message=error_message,
                summarization_time=0.0,
                endpoint="/extract-template"
            )
            
            return _extraction_failure_response(
                file.filename if file and file.filename else None,
                f"INVALID_FILE_FORMAT: The file '{file.filename if file and file.filename else 'unknown'}' appears to be corrupted, invalid, or in an unsupported format for template extraction. Error: {str(e)}. Please verify the file is not corrupted, is a valid {file_ext if 'file_ext' in locals() else 'document'} file, and try uploading again. If the file was converted from another format, try re-saving it from the original application.",
            )
        except Exception as e:
            cleanup_file(temp_file_path)
            try:
                shutil.rmtree(temp_dir)
            except (OSError, PermissionError) as cleanup_error:
                logging.warning(f"Could not remove temp directory {temp_dir}: {str(cleanup_error)}")
            
            # Calculate total time even for errors
            total_time_taken = time.time() - start_time if 'start_time' in locals() else 0.0
            error_message = f"Error processing file: {str(e)}"
            
            # Determine specific error type
            error_type = "TEMPLATE_EXTRACTION_ERROR"
            error_detail = str(e).lower()
            
            if "corrupt" in error_detail or "invalid" in error_detail or "malformed" in error_detail:
                error_type = "CORRUPTED_FILE"
                detail_msg = f"{error_type}: The file '{file.filename if file and file.filename else 'unknown'}' appears to be corrupted or malformed during template extraction. Error: {str(e)}. Please verify the file integrity, try re-saving it from the source application, or upload a different copy of the file."
            elif "timeout" in error_detail or "timed out" in error_detail:
                error_type = "TEMPLATE_EXTRACTION_TIMEOUT"
                detail_msg = f"{error_type}: Template extraction timed out while processing '{file.filename if file and file.filename else 'unknown'}'. The file may be too complex or large, or the AI service may be slow. Please try a smaller file or contact support if the issue persists."
            elif "memory" in error_detail or "out of memory" in error_detail:
                error_type = "INSUFFICIENT_MEMORY"
                detail_msg = f"{error_type}: The server ran out of memory while processing '{file.filename if file and file.filename else 'unknown'}' for template extraction. The file may be too large or complex. Please try a smaller file or split the document into smaller parts."
            elif "ai" in error_detail and ("unavailable" in error_detail or "404" in error_detail or "not found" in error_detail):
                error_type = "AI_SERVICE_UNAVAILABLE"
                detail_msg = f"{error_type}: The AI service required for template extraction is unavailable. Error: {str(e)}. Please try again later or contact support if the issue persists."
            elif "template" in error_detail and ("not found" in error_detail or "unavailable" in error_detail):
                error_type = "TEMPLATE_SERVICE_UNAVAILABLE"
                detail_msg = f"{error_type}: The template service is unavailable. Error: {str(e)}. Please try again later or use dynamic extraction by omitting the document_type parameter."
            elif "incorrect password" in error_detail or "password error" in error_detail:
                fn = file.filename if file and file.filename else "unknown"
                detail_msg = (
                    f"PDF_PASSWORD_REQUIRED: The file '{fn}' is password-protected or requires a password to open. "
                    "Please remove the PDF password or upload an unencrypted copy and try again."
                )
            else:
                detail_msg = f"{error_type}: Failed to extract template data from file '{file.filename if file and file.filename else 'unknown'}'. Error: {str(e)}. Please check the file format, ensure it's not corrupted, and try again. If the problem persists, the file may contain unsupported content or features."
            
            # Log error details
            log_extraction_details(
                filename=file.filename if file and file.filename else "unknown",
                method="Error",
                extraction_time=0.0,
                total_time=total_time_taken,
                accuracy_score=0.0,
                char_count=0,
                word_count=0,
                document_type=None,
                document_type_detection_time=0.0,
                document_type_detection_confidence=None,
                error_message=error_message,
                summarization_time=0.0,
                endpoint="/extract-template"
            )
            
            logging.error(f"Error processing file {file.filename if file and file.filename else 'unknown'}: {str(e)}", exc_info=True)
            return _extraction_failure_response(file.filename if file and file.filename else None, detail_msg)
    
    except (IOError, OSError) as e:
        # File system errors
        logging.error(f"File system error in extract-template endpoint for {file.filename if file and file.filename else 'unknown'}: {str(e)}", exc_info=True)
        total_time_taken = time.time() - start_time if 'start_time' in locals() else 0.0
        error_message = f"File system error: {str(e)}"
        
        error_type = "FILE_SYSTEM_ERROR"
        error_detail = str(e).lower()
        
        if "no space left" in error_detail or "disk full" in error_detail:
            error_type = "DISK_FULL"
            detail_msg = f"{error_type}: The server's disk storage is full. Cannot process the file '{file.filename if file and file.filename else 'unknown'}' for template extraction. Please contact the system administrator or try again later."
        elif "permission denied" in error_detail or "access denied" in error_detail:
            error_type = "FILE_SYSTEM_PERMISSION_DENIED"
            detail_msg = f"{error_type}: Cannot access files due to permission restrictions during template extraction. Error: {str(e)}. Please contact the system administrator to fix file system permissions."
        elif "read-only" in error_detail or "readonly" in error_detail:
            error_type = "READ_ONLY_FILE_SYSTEM"
            detail_msg = f"{error_type}: The file system is read-only. Cannot write temporary files needed for template extraction processing. Please contact the system administrator."
        else:
            detail_msg = f"{error_type}: A file system error occurred while processing '{file.filename if file and file.filename else 'unknown'}' for template extraction. Error: {str(e)}. This may be due to disk issues, permission problems, or file system errors. Please try again later or contact support if the issue persists."
        
        log_extraction_details(
            filename=file.filename if file and file.filename else "unknown",
            method="Error",
            extraction_time=0.0,
            total_time=total_time_taken,
            accuracy_score=0.0,
            char_count=0,
            word_count=0,
            document_type=None,
            document_type_detection_time=0.0,
            error_message=error_message,
            summarization_time=0.0
        )
        
        return _extraction_failure_response(file.filename if file and file.filename else None, detail_msg)
    except MemoryError as e:
        # Memory errors
        logging.error(f"Memory error in extract-template endpoint for {file.filename if file and file.filename else 'unknown'}: {str(e)}", exc_info=True)
        total_time_taken = time.time() - start_time if 'start_time' in locals() else 0.0
        error_message = f"Memory error: {str(e)}"
        
        log_extraction_details(
            filename=file.filename if file and file.filename else "unknown",
            method="Error",
            extraction_time=0.0,
            total_time=total_time_taken,
            accuracy_score=0.0,
            char_count=0,
            word_count=0,
            document_type=None,
            document_type_detection_time=0.0,
            error_message=error_message,
            summarization_time=0.0
        )
        
        return _extraction_failure_response(
            file.filename if file and file.filename else None,
            f"INSUFFICIENT_MEMORY: The file '{file.filename if file and file.filename else 'unknown'}' is too large or complex to process with the available server memory for template extraction. Please try: (1) Uploading a smaller file, (2) Splitting the document into smaller parts, (3) Reducing image quality or resolution in the file, or (4) Contacting support for assistance with large file processing.",
        )
    except Exception as e:
        # Catch-all for any other unexpected errors
        logging.error(f"Unexpected error in extract-template endpoint for {file.filename if file and file.filename else 'unknown'}: {type(e).__name__}: {str(e)}", exc_info=True)
        total_time_taken = time.time() - start_time if 'start_time' in locals() else 0.0
        error_message = f"Unexpected error: {type(e).__name__}: {str(e)}"
        
        log_extraction_details(
            filename=file.filename if file and file.filename else "unknown",
            method="Error",
            extraction_time=0.0,
            total_time=total_time_taken,
            accuracy_score=0.0,
            char_count=0,
            word_count=0,
            document_type=None,
            document_type_detection_time=0.0,
            error_message=error_message,
            summarization_time=0.0
        )
        
        return _extraction_failure_response(
            file.filename if file and file.filename else None,
            f"INTERNAL_SERVER_ERROR: An unexpected error occurred while processing '{file.filename if file and file.filename else 'unknown'}' for template extraction. Error type: {type(e).__name__}, Error: {str(e)}. Please try again later. If the problem persists, please contact support with the error details and file information.",
        )


@app.post("/extract-summary", response_model=ExtractionResponse, response_model_exclude_unset=True)
async def extract_summary_api(
    file: UploadFile = File(...)
) -> ExtractionResponse:
    """Extract text from uploaded document and generate a summary.
    
    Performs hybrid OCR extraction first, then summarizes the extracted text.
    The summary handles mixed languages effectively and preserves important
    details like dates, numbers, names, and amounts.
    
    Supported formats:
        - PDF: Native text extraction + AI OCR for scanned pages
        - DOCX: Native extraction + AI OCR for embedded images
        - Images: JPG, JPEG, PNG, BMP, GIF, WEBP, TIF, TIFF - AI OCR
    
    Args:
        file: Uploaded file to process. Must have a valid filename and extension.
        
    Returns:
        ExtractionResponse: Extracted text with summary. Includes both text
                           and summary fields populated.
        Operational failures return HTTP 200 with success=False and message set.
                           
    Raises:
        HTTPException: Only for unexpected cases outside the normal response model.
    """
    start_time = time.time()
    logging.info(f"Starting text extraction with summarization request for file: {file.filename if file and file.filename else 'unknown'}")
    
    try:
        allowed_extensions = ['pdf', 'docx', 'jpg', 'jpeg', 'png', 'bmp', 'gif', 'webp', 'tif', 'tiff']
        
        # Validate filename
        if not file.filename:
            logging.warning("Extract-summary request rejected: missing filename")
            return _extraction_failure_response(
                None,
                "FILENAME_REQUIRED: The uploaded file must have a filename for summary extraction. Please ensure your file upload includes a valid filename. This is required to determine the file type and process the document correctly.",
            )
        
        # Validate filename length and characters
        if len(file.filename) > 255:
            logging.warning(f"Extract-summary request rejected: filename too long ({len(file.filename)} characters)")
            return _extraction_failure_response(
                file.filename,
                f"FILENAME_TOO_LONG: The filename '{file.filename[:50]}...' is too long (maximum 255 characters). Please rename the file to a shorter name and try again.",
            )
        
        # Check for invalid characters in filename
        invalid_chars = ['<', '>', ':', '"', '|', '?', '*', '\\', '/']
        if any(char in file.filename for char in invalid_chars):
            logging.warning(f"Extract-summary request rejected: invalid characters in filename: {file.filename}")
            return _extraction_failure_response(
                file.filename,
                f"INVALID_FILENAME_CHARACTERS: The filename '{file.filename}' contains invalid characters ({', '.join(invalid_chars)}). Please rename the file to remove these characters and try again.",
            )
        
        # Safely extract file extension
        filename_parts = file.filename.rsplit('.', 1)
        if len(filename_parts) < 2:
            logging.warning(f"Extract-summary request rejected: file has no extension for file: {file.filename}")
            return _extraction_failure_response(
                file.filename,
                f"FILE_EXTENSION_MISSING: The file '{file.filename}' does not have a file extension. Please ensure your file has an extension (e.g., .pdf, .docx, .jpg). Supported formats: {', '.join(allowed_extensions)}. If your file has an extension, make sure it's not hidden or truncated.",
            )
        file_ext = filename_parts[-1].lower()
        logging.debug(f"Detected file extension: {file_ext} for file: {file.filename}")
        
        if file_ext not in allowed_extensions:
            logging.warning(f"Extract-summary request rejected: unsupported file type '{file_ext}' for file: {file.filename}")
            return _extraction_failure_response(
                file.filename,
                f"UNSUPPORTED_FILE_TYPE: The file type '{file_ext}' is not supported for summary extraction. Supported file formats are: {', '.join(allowed_extensions)}. Please convert your file to one of these formats or upload a file with a supported extension. Note: File extensions are case-insensitive (e.g., .PDF, .pdf, .Pdf are all accepted).",
            )
        
        # Validate file size
        max_file_size = MAX_FILE_SIZE_MB * 1024 * 1024
        try:
            file.file.seek(0, 2)  # Seek to end
            file_size = file.file.tell()
            file.file.seek(0)  # Reset to beginning
        except (IOError, OSError) as e:
            logging.error(f"Error reading file size for {file.filename}: {str(e)}", exc_info=True)
            error_type = "FILE_READ_ERROR"
            if "Permission denied" in str(e).lower() or "access denied" in str(e).lower():
                error_type = "FILE_PERMISSION_DENIED"
                detail_msg = f"{error_type}: Cannot read the file '{file.filename}' due to permission restrictions. Please ensure the file is not locked by another application, is not read-only, and you have proper access permissions."
            elif "No such file" in str(e).lower() or "file not found" in str(e).lower():
                error_type = "FILE_NOT_FOUND"
                detail_msg = f"{error_type}: The file '{file.filename}' could not be found or accessed. Please verify the file exists and is accessible."
            elif "corrupt" in str(e).lower() or "invalid" in str(e).lower():
                error_type = "FILE_CORRUPTED"
                detail_msg = f"{error_type}: The file '{file.filename}' appears to be corrupted or invalid. Please verify the file integrity and try uploading again. If the problem persists, try re-saving or re-exporting the file from its source application."
            else:
                detail_msg = f"{error_type}: Unable to read the file '{file.filename}'. Error: {str(e)}. Please ensure the file is valid, not corrupted, and try again. If the issue persists, try re-uploading the file."
            return _extraction_failure_response(file.filename, detail_msg)
        
        if file_size <= 0:
            logging.warning(f"Extract-summary request rejected: empty file for {file.filename}")
            return _extraction_failure_response(
                file.filename,
                f"EMPTY_FILE: The file '{file.filename}' is empty (0 bytes). Please upload a file that contains content. Empty files cannot be processed for summary extraction.",
            )
        
        if file_size > max_file_size:
            file_size_mb = file_size / (1024*1024)
            logging.warning(f"Extract-summary request rejected: file too large ({file_size_mb:.1f}MB) for file: {file.filename}")
            return _extraction_failure_response(
                file.filename,
                f"FILE_TOO_LARGE: The file '{file.filename}' is {file_size_mb:.1f}MB, which exceeds the maximum allowed size of {MAX_FILE_SIZE_MB}MB for summary extraction. Please compress the file, split it into smaller files, or use a file with less content. For PDFs, consider reducing image quality or removing unnecessary pages. For images, consider resizing or compressing before upload.",
            )
        
        logging.info(f"File validation passed for {file.filename} ({file_size / (1024*1024):.2f}MB, type: {file_ext})")
        
        # Create temporary directory and file
        try:
            temp_dir = tempfile.mkdtemp()
            safe_filename = os.path.basename(file.filename) if file.filename else "uploaded_file"
            temp_file_path = os.path.join(temp_dir, safe_filename)
            
            try:
                with open(temp_file_path, 'wb') as buffer:
                    shutil.copyfileobj(file.file, buffer)
                logging.debug(f"File saved to temporary location: {temp_file_path}")
            except (IOError, OSError) as e:
                logging.error(f"Error writing file to temporary location for {file.filename}: {str(e)}", exc_info=True)
                try:
                    shutil.rmtree(temp_dir)
                except Exception:
                    pass
                return _extraction_failure_response(
                    file.filename,
                    f"Error saving uploaded file: {str(e)}. Please try again.",
                )
        except (OSError, PermissionError) as e:
            logging.error(f"Error creating temporary directory for {file.filename}: {str(e)}", exc_info=True)
            return _extraction_failure_response(
                file.filename,
                f"Error creating temporary storage: {str(e)}. Please try again.",
            )
        
        try:
            logging.info(f"Starting text extraction using {file_ext.upper()} processor for file: {file.filename}")
            loop = asyncio.get_running_loop()
            data = await loop.run_in_executor(
                _batch_executor,
                lambda: _sync_extract_summary(temp_file_path, file_ext, file.filename or "uploaded_file")
            )
            result = data["result"]
            accuracy = data["accuracy"]
            method = data["method"]
            extraction_time = data["extraction_time"]
            summary = data["summary"]
            summarization_time = data["summarization_time"]
            logging.debug(f"Extraction and summarization completed: method={method}, accuracy={accuracy:.1f}%, summarization_time={summarization_time:.2f}s")
            
            # Treat AI/OCR error responses as extraction failure
            if is_extraction_error(result):
                reason = parse_extraction_error_reason(result)
                total_time_taken = time.time() - start_time
                log_extraction_details(
                    filename=file.filename,
                    method=method or "Error",
                    extraction_time=extraction_time,
                    total_time=total_time_taken,
                    accuracy_score=accuracy,
                    char_count=0,
                    word_count=0,
                    document_type=None,
                    document_type_detection_time=0.0,
                    document_type_detection_confidence=None,
                    error_message=f"Extraction failed: {reason}",
                    summarization_time=0.0,
                    endpoint="/extract-summary"
                )
                cleanup_file(temp_file_path)
                try:
                    shutil.rmtree(temp_dir)
                except (OSError, PermissionError) as e:
                    logging.warning(f"Could not remove temp directory {temp_dir}: {str(e)}")
                return ExtractionResponse(
                    success=False,
                    filename=file.filename,
                    text=result,
                    accuracy=accuracy,
                    timestamp=datetime.datetime.now().isoformat(),
                    message=f"Extraction failed: {reason}",
                    summary=None,
                    extractiontimetaken=extraction_time,
                    summarytimetaken=summarization_time,
                    totaltimetaken=total_time_taken,
                )
            
            word_count = len(re.findall(r'\w+', result)) if result else 0
            char_count = len(result) if result else 0
            
            # Calculate total time (extraction + summarization)
            total_time_taken = time.time() - start_time
            
            logging.info(
                f"Extract-summary completed successfully for {file.filename}: "
                f"method={method}, accuracy={accuracy:.1f}%, "
                f"chars={char_count}, words={word_count}, "
                f"extraction_time={extraction_time:.2f}s, summarization_time={summarization_time:.2f}s, "
                f"total_time={total_time_taken:.2f}s"
            )
            
            log_extraction_details(
                filename=file.filename,
                method=method,
                extraction_time=extraction_time,
                total_time=total_time_taken,
                accuracy_score=accuracy,
                char_count=char_count,
                word_count=word_count,
                document_type=None,
                document_type_detection_time=0.0,
                document_type_detection_confidence=None,
                error_message=None,
                summarization_time=summarization_time,
                endpoint="/extract-summary"
            )
            
            cleanup_file(temp_file_path)
            try:
                shutil.rmtree(temp_dir)
            except (OSError, PermissionError) as e:
                logging.warning(f"Could not remove temp directory {temp_dir}: {str(e)}")
            
            logging.debug(f"Cleanup completed for {file.filename}")
            
            return ExtractionResponse(
                success=True,
                filename=file.filename,
                text=result,
                accuracy=accuracy,
                timestamp=datetime.datetime.now().isoformat(),
                message="Extraction and summarization completed successfully" if summary else "Extraction completed successfully (summarization failed)",
                summary=summary if summary else None,
                extractiontimetaken=extraction_time,
                summarytimetaken=summarization_time,
                totaltimetaken=total_time_taken,
            )
            
        except FileNotFoundError as e:
            logging.error(f"File not found during summary extraction for {file.filename if file and file.filename else 'unknown'}: {str(e)}", exc_info=True)
            cleanup_file(temp_file_path)
            try:
                shutil.rmtree(temp_dir)
            except (OSError, PermissionError) as cleanup_error:
                logging.warning(f"Could not remove temp directory {temp_dir}: {str(cleanup_error)}")
            
            total_time_taken = time.time() - start_time if 'start_time' in locals() else 0.0
            error_message = f"File not found: {str(e)}"
            
            log_extraction_details(
                filename=file.filename if file and file.filename else "unknown",
                method="Error",
                extraction_time=0.0,
                total_time=total_time_taken,
                accuracy_score=0.0,
                char_count=0,
                word_count=0,
                document_type=None,
                document_type_detection_time=0.0,
                document_type_detection_confidence=None,
                error_message=error_message,
                summarization_time=0.0,
                endpoint="/extract-summary"
            )
            
            return _extraction_failure_response(
                file.filename if file and file.filename else None,
                f"FILE_NOT_FOUND: The temporary file for '{file.filename if file and file.filename else 'unknown'}' was not found during summary extraction processing. Error: {str(e)}. This may indicate the file was deleted or moved during processing. Please try uploading the file again.",
            )
        except PermissionError as e:
            logging.error(f"Permission denied during summary extraction for {file.filename if file and file.filename else 'unknown'}: {str(e)}", exc_info=True)
            cleanup_file(temp_file_path)
            try:
                shutil.rmtree(temp_dir)
            except (OSError, PermissionError) as cleanup_error:
                logging.warning(f"Could not remove temp directory {temp_dir}: {str(cleanup_error)}")
            
            total_time_taken = time.time() - start_time if 'start_time' in locals() else 0.0
            error_message = f"Permission denied: {str(e)}"
            
            log_extraction_details(
                filename=file.filename if file and file.filename else "unknown",
                method="Error",
                extraction_time=0.0,
                total_time=total_time_taken,
                accuracy_score=0.0,
                char_count=0,
                word_count=0,
                document_type=None,
                document_type_detection_time=0.0,
                document_type_detection_confidence=None,
                error_message=error_message,
                summarization_time=0.0,
                endpoint="/extract-summary"
            )
            
            return _extraction_failure_response(
                file.filename if file and file.filename else None,
                f"PERMISSION_DENIED: Cannot access the file '{file.filename if file and file.filename else 'unknown'}' due to permission restrictions during summary extraction. Error: {str(e)}. Please ensure the file is not locked by another application and try again.",
            )
        except ValueError as e:
            logging.error(f"Invalid file format during summary extraction for {file.filename if file and file.filename else 'unknown'}: {str(e)}", exc_info=True)
            cleanup_file(temp_file_path)
            try:
                shutil.rmtree(temp_dir)
            except (OSError, PermissionError) as cleanup_error:
                logging.warning(f"Could not remove temp directory {temp_dir}: {str(cleanup_error)}")
            
            total_time_taken = time.time() - start_time if 'start_time' in locals() else 0.0
            error_message = f"Invalid file format: {str(e)}"
            
            log_extraction_details(
                filename=file.filename if file and file.filename else "unknown",
                method="Error",
                extraction_time=0.0,
                total_time=total_time_taken,
                accuracy_score=0.0,
                char_count=0,
                word_count=0,
                document_type=None,
                document_type_detection_time=0.0,
                document_type_detection_confidence=None,
                error_message=error_message,
                summarization_time=0.0,
                endpoint="/extract-summary"
            )
            
            return _extraction_failure_response(
                file.filename if file and file.filename else None,
                f"INVALID_FILE_FORMAT: The file '{file.filename if file and file.filename else 'unknown'}' appears to be corrupted, invalid, or in an unsupported format for summary extraction. Error: {str(e)}. Please verify the file is not corrupted, is a valid {file_ext if 'file_ext' in locals() else 'document'} file, and try uploading again. If the file was converted from another format, try re-saving it from the original application.",
            )
        except Exception as e:
            logging.error(f"Error during text extraction for {file.filename if file and file.filename else 'unknown'}: {str(e)}", exc_info=True)
            cleanup_file(temp_file_path)
            try:
                shutil.rmtree(temp_dir)
            except (OSError, PermissionError) as cleanup_error:
                logging.warning(f"Could not remove temp directory {temp_dir}: {str(cleanup_error)}")
            
            # Calculate total time even for errors
            total_time_taken = time.time() - start_time if 'start_time' in locals() else 0.0
            error_message = f"Error processing file: {str(e)}"
            
            # Determine specific error type
            error_type = "SUMMARY_EXTRACTION_ERROR"
            error_detail = str(e).lower()
            
            if "corrupt" in error_detail or "invalid" in error_detail or "malformed" in error_detail:
                error_type = "CORRUPTED_FILE"
                detail_msg = f"{error_type}: The file '{file.filename if file and file.filename else 'unknown'}' appears to be corrupted or malformed during summary extraction. Error: {str(e)}. Please verify the file integrity, try re-saving it from the source application, or upload a different copy of the file."
            elif "timeout" in error_detail or "timed out" in error_detail:
                error_type = "SUMMARY_EXTRACTION_TIMEOUT"
                detail_msg = f"{error_type}: Summary extraction timed out while processing '{file.filename if file and file.filename else 'unknown'}'. The file may be too complex or large, or the AI service may be slow. Please try a smaller file or contact support if the issue persists."
            elif "memory" in error_detail or "out of memory" in error_detail:
                error_type = "INSUFFICIENT_MEMORY"
                detail_msg = f"{error_type}: The server ran out of memory while processing '{file.filename if file and file.filename else 'unknown'}' for summary extraction. The file may be too large or complex. Please try a smaller file or split the document into smaller parts."
            elif "ai" in error_detail and ("unavailable" in error_detail or "404" in error_detail or "not found" in error_detail):
                error_type = "AI_SERVICE_UNAVAILABLE"
                detail_msg = f"{error_type}: The AI service required for summary extraction is unavailable. Error: {str(e)}. Please try again later or contact support if the issue persists."
            elif "incorrect password" in error_detail or "password error" in error_detail:
                fn = file.filename if file and file.filename else "unknown"
                detail_msg = (
                    f"PDF_PASSWORD_REQUIRED: The file '{fn}' is password-protected or requires a password to open. "
                    "Please remove the PDF password or upload an unencrypted copy and try again."
                )
            else:
                detail_msg = f"{error_type}: Failed to extract text and generate summary from file '{file.filename if file and file.filename else 'unknown'}'. Error: {str(e)}. Please check the file format, ensure it's not corrupted, and try again. If the problem persists, the file may contain unsupported content or features."
            
            # Log error details
            log_extraction_details(
                filename=file.filename if file and file.filename else "unknown",
                method="Error",
                extraction_time=0.0,
                total_time=total_time_taken,
                accuracy_score=0.0,
                char_count=0,
                word_count=0,
                document_type=None,
                document_type_detection_time=0.0,
                document_type_detection_confidence=None,
                error_message=error_message,
                summarization_time=0.0,
                endpoint="/extract-summary"
            )
            
            return _extraction_failure_response(file.filename if file and file.filename else None, detail_msg)
    
    except (IOError, OSError) as e:
        # File system errors
        logging.error(f"File system error in extract-summary endpoint for {file.filename if file and file.filename else 'unknown'}: {str(e)}", exc_info=True)
        total_time_taken = time.time() - start_time if 'start_time' in locals() else 0.0
        error_message = f"File system error: {str(e)}"
        
        error_type = "FILE_SYSTEM_ERROR"
        error_detail = str(e).lower()
        
        if "no space left" in error_detail or "disk full" in error_detail:
            error_type = "DISK_FULL"
            detail_msg = f"{error_type}: The server's disk storage is full. Cannot process the file '{file.filename if file and file.filename else 'unknown'}' for summary extraction. Please contact the system administrator or try again later."
        elif "permission denied" in error_detail or "access denied" in error_detail:
            error_type = "FILE_SYSTEM_PERMISSION_DENIED"
            detail_msg = f"{error_type}: Cannot access files due to permission restrictions during summary extraction. Error: {str(e)}. Please contact the system administrator to fix file system permissions."
        elif "read-only" in error_detail or "readonly" in error_detail:
            error_type = "READ_ONLY_FILE_SYSTEM"
            detail_msg = f"{error_type}: The file system is read-only. Cannot write temporary files needed for summary extraction processing. Please contact the system administrator."
        else:
            detail_msg = f"{error_type}: A file system error occurred while processing '{file.filename if file and file.filename else 'unknown'}' for summary extraction. Error: {str(e)}. This may be due to disk issues, permission problems, or file system errors. Please try again later or contact support if the issue persists."
        
        log_extraction_details(
            filename=file.filename if file and file.filename else "unknown",
            method="Error",
            extraction_time=0.0,
            total_time=total_time_taken,
            accuracy_score=0.0,
            char_count=0,
            word_count=0,
            document_type=None,
            document_type_detection_time=0.0,
            error_message=error_message,
            summarization_time=0.0
        )
        
        return _extraction_failure_response(file.filename if file and file.filename else None, detail_msg)
    except MemoryError as e:
        # Memory errors
        logging.error(f"Memory error in extract-summary endpoint for {file.filename if file and file.filename else 'unknown'}: {str(e)}", exc_info=True)
        total_time_taken = time.time() - start_time if 'start_time' in locals() else 0.0
        error_message = f"Memory error: {str(e)}"
        
        log_extraction_details(
            filename=file.filename if file and file.filename else "unknown",
            method="Error",
            extraction_time=0.0,
            total_time=total_time_taken,
            accuracy_score=0.0,
            char_count=0,
            word_count=0,
            document_type=None,
            document_type_detection_time=0.0,
            error_message=error_message,
            summarization_time=0.0
        )
        
        return _extraction_failure_response(
            file.filename if file and file.filename else None,
            f"INSUFFICIENT_MEMORY: The file '{file.filename if file and file.filename else 'unknown'}' is too large or complex to process with the available server memory for summary extraction. Please try: (1) Uploading a smaller file, (2) Splitting the document into smaller parts, (3) Reducing image quality or resolution in the file, or (4) Contacting support for assistance with large file processing.",
        )
    except Exception as e:
        # Catch-all for any other unexpected errors
        logging.error(f"Unexpected error in extract-summary endpoint for {file.filename if file and file.filename else 'unknown'}: {type(e).__name__}: {str(e)}", exc_info=True)
        total_time_taken = time.time() - start_time if 'start_time' in locals() else 0.0
        error_message = f"Unexpected error: {type(e).__name__}: {str(e)}"
        
        log_extraction_details(
            filename=file.filename if file and file.filename else "unknown",
            method="Error",
            extraction_time=0.0,
            total_time=total_time_taken,
            accuracy_score=0.0,
            char_count=0,
            word_count=0,
            document_type=None,
            document_type_detection_time=0.0,
            error_message=error_message,
            summarization_time=0.0,
            endpoint="/extract-summary"
        )
        
        return _extraction_failure_response(
            file.filename if file and file.filename else None,
            f"INTERNAL_SERVER_ERROR: An unexpected error occurred while processing '{file.filename if file and file.filename else 'unknown'}' for summary extraction. Error type: {type(e).__name__}, Error: {str(e)}. Please try again later. If the problem persists, please contact support with the error details and file information.",
        )


@app.post("/batch/extract-text/{jobid}", response_model=BatchProcessingResponse, response_model_exclude_unset=True)
async def batch_extract_text(
    jobid: str,
    domain: str = Query(..., description="Domain folder name (e.g., '1-2', 'Invoice_01')"),
) -> BatchProcessingResponse:
    """Batch process files in a JOBID folder for text extraction.
    
    Processes all files in the specified JOBID folder, extracts text from each file,
    saves .txt files alongside source files, and creates a consolidated {jobid}.json
    output file at app/data/Workspaces/inputJsonFiles/<domain>/{jobid}.json.
    
    The jobid parameter is the folder name (e.g., "jobid", "bisjobid").
    - Input folder: app/data/Workspaces/uploads/<domain>/{jobid}/
    - Output file: app/data/Workspaces/inputJsonFiles/<domain>/{jobid}.json
    - JSON contains: "jobid": "{jobid}" (the actual folder name)
    
    Each folder should contain an Input.json file with metadata about the files.
    
    Args:
        jobid: The folder name which serves as the JOBID (e.g., "jobid", "bisjobid").
              This folder name is used for:
              - Finding the input folder
              - Creating output filename: {jobid}.json
              - Setting "jobid" field in JSON output
    
    Returns:
        BatchProcessingResponse: Processing results with file-by-file details.
    
    Raises:
        HTTPException: Not used for standard batch failures; returns 200 with success False.
    """
    domain = _sanitize_domain(domain)
    start_time = time.time()
    logging.info(f"Starting batch text extraction for JOBID: {jobid}, domain: {domain}")
    
    try:
        from services.batch_processor import process_jobid
        
        lock_key = _normalize_jobid_for_lock(jobid)
        async with _jobid_locks_mutex:
            if lock_key not in _jobid_locks:
                _jobid_locks[lock_key] = asyncio.Lock()
            jobid_lock = _jobid_locks[lock_key]
        async with jobid_lock:
            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(
                _batch_executor,
                lambda j=jobid, d=domain: process_jobid(j, 'extract-text', domain=d)
            )
        
        # Convert file results to Pydantic models
        file_results = []
        for file_result in result.get('files', []):
            text = None
            accuracy = None
            if file_result.get('extraction'):
                ext_data = file_result['extraction']
                text = ext_data.get('text', '')
                accuracy = ext_data.get('accuracy', 0.0)
            
            file_results.append(FileProcessingResult(
                filename=file_result.get('filename', ''),
                text=text,
                accuracy=accuracy,
                txt_file=file_result.get('txt_file')
            ))
        
        processing_time = time.time() - start_time
        
        logging.info(
            f"Batch text extraction completed for JOBID {jobid}: "
            f"successful={result.get('successful', 0)}, "
            f"failed={result.get('failed', 0)}, "
            f"total={result.get('total_files', 0)}, "
            f"processing_time={processing_time:.2f}s"
        )
        
        default_msg = f"Successfully processed {result.get('successful', 0)} of {result.get('total_files', 0)} files"
        successful = result.get('successful', 0)
        return BatchProcessingResponse(
            success=successful > 0,
            jobid=result.get('jobid', jobid),
            output_file=result.get('output_file', ''),
            raw_text=result.get('raw_text'),
            raw_text_file=result.get('raw_text_file'),
            files=file_results,
            message=result.get('message', default_msg),
            timestamp=datetime.datetime.now().isoformat()
        )
    
    except FileNotFoundError as e:
        logging.error(f"JOBID folder not found for batch text extraction: JOBID={jobid}, error={str(e)}", exc_info=True)
        error_msg = str(e)
        if "Input.json" in error_msg:
            return _batch_processing_failure(
                jobid,
                f"INPUT_JSON_NOT_FOUND: The Input.json file is missing in the JOBID folder '{jobid}' (domain='{domain}'). Each JOBID folder must contain an Input.json file with processing metadata. Please ensure the Input.json file exists in app/data/Workspaces/uploads/{domain}/{jobid}/Input.json with the required fields: scannedFileCount, outputFormat, hasSubFolder, and output.",
            )
        return _batch_processing_failure(
            jobid,
            f"JOBID_FOLDER_NOT_FOUND: The JOBID folder '{jobid}' was not found. Expected location: app/data/Workspaces/uploads/{domain}/{jobid}/. Please verify: (1) The JOBID folder name is correct, (2) The folder exists in the uploads directory, (3) The folder contains files to process. Error details: {error_msg}",
        )
    except ValueError as e:
        logging.error(f"Invalid Input.json or parameters for batch text extraction: JOBID={jobid}, error={str(e)}", exc_info=True)
        error_msg = str(e)
        if "Input.json" in error_msg or "required field" in error_msg.lower():
            return _batch_processing_failure(
                jobid,
                f"INVALID_INPUT_JSON: The Input.json file in JOBID folder '{jobid}' is invalid or missing required fields. Error: {error_msg}. Please ensure Input.json contains all required fields: 'scannedFileCount' (integer), 'outputFormat' (string: pdf, jpg, png, etc.), 'hasSubFolder' (boolean), and 'output' (string). The file must be valid JSON format.",
            )
        if "extraction_type" in error_msg.lower():
            return _batch_processing_failure(
                jobid,
                f"INVALID_EXTRACTION_TYPE: {error_msg}. Valid extraction types are: 'extract-text', 'extract-template', 'extract-summary'.",
            )
        return _batch_processing_failure(
            jobid,
            f"INVALID_BATCH_REQUEST: Invalid parameters for batch processing JOBID '{jobid}'. Error: {error_msg}. Please verify the JOBID folder structure and Input.json file are correct.",
        )
    except Exception as e:
        logging.error(f"Error in batch text extraction for JOBID {jobid}: {str(e)}", exc_info=True)
        error_type = "BATCH_PROCESSING_ERROR"
        error_detail = str(e).lower()
        
        if "permission denied" in error_detail or "access denied" in error_detail:
            error_type = "BATCH_PERMISSION_DENIED"
            detail_msg = f"{error_type}: Cannot access files in JOBID folder '{jobid}' due to permission restrictions. Please ensure the folder and files have proper read/write permissions. Error: {str(e)}"
        elif "no space left" in error_detail or "disk full" in error_detail:
            error_type = "DISK_FULL"
            detail_msg = f"{error_type}: Cannot process batch for JOBID '{jobid}' because the server's disk is full. Please contact the system administrator or try again later."
        elif "timeout" in error_detail or "timed out" in error_detail:
            error_type = "BATCH_PROCESSING_TIMEOUT"
            detail_msg = f"{error_type}: Batch processing for JOBID '{jobid}' timed out. The batch may contain too many files or files that are too large. Please try processing fewer files at once or contact support."
        else:
            detail_msg = f"{error_type}: Failed to process batch for JOBID '{jobid}'. Error: {str(e)}. Please verify the JOBID folder structure, Input.json file, and file contents are correct. Check server logs for more details."
        
        return _batch_processing_failure(jobid, detail_msg)


@app.post("/batch/extract-template/{jobid}", response_model=BatchExtractTemplateResponse)
async def batch_extract_template(
    jobid: str,
    domain: str = Query(..., description="Domain folder name (e.g., '1-2', 'Invoice_01')"),
    auth_token: str = Depends(get_validated_auth_token),
) -> BatchExtractTemplateResponse:
    """Batch process files in a JOBID folder for template-based extraction.
    
    Processes all files in the specified JOBID folder, extracts text and structured
    data from each file, saves .txt files alongside source files, and creates a
    consolidated {jobid}.json output file at app/data/Workspaces/inputJsonFiles/<domain>/{jobid}.json.
    
    The jobid parameter is the folder name (e.g., "jobid", "bisjobid").
    - Input folder: app/data/Workspaces/uploads/<domain>/{jobid}/
    - Output file: app/data/Workspaces/inputJsonFiles/<domain>/{jobid}.json
    - JSON contains: "jobid": "{jobid}" (the actual folder name)
    
    Each folder should contain an Input.json file with metadata about the files.
    
    Args:
        jobid: The folder name which serves as the JOBID (e.g., "jobid", "bisjobid").
              This folder name is used for:
              - Finding the input folder
              - Creating output filename: {jobid}.json
              - Setting "jobid" field in JSON output
    
    Returns:
        BatchExtractTemplateResponse: Response with DocumentsFile.documents[]
                                     containing one document with success,
                                     jobid, name, path, IndicesCount,
                                     docTypeId, document_type, documentIndices,
                                     append, delete_images, validation_passed,
                                     message, timestamp.
    
    Raises:
        HTTPException: 401 if authentication fails (via dependency).
    """
    domain = _sanitize_domain(domain)
    start_time = time.time()
    logging.info(f"Starting batch template extraction for JOBID: {jobid}, domain: {domain}")
    
    try:
        from services.batch_processor import process_jobid
        
        lock_key = _normalize_jobid_for_lock(jobid)
        async with _jobid_locks_mutex:
            if lock_key not in _jobid_locks:
                _jobid_locks[lock_key] = asyncio.Lock()
            jobid_lock = _jobid_locks[lock_key]
        async with jobid_lock:
            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(
                _batch_executor,
                lambda j=jobid, tok=auth_token, d=domain: process_jobid(
                    j,
                    'extract-template',
                    domain=d,
                    auth_token=tok,
                )
            )
        
        processing_time = time.time() - start_time
        
        # Log completion
        validation_passed = result.get('validation_passed')
        logging.info(
            f"Batch template extraction completed for JOBID {jobid}: "
            f"successful={result.get('successful', 0)}, "
            f"failed={result.get('failed', 0)}, "
            f"total={result.get('total_files', 0)}, "
            f"validation_passed={validation_passed}, "
            f"processing_time={processing_time:.2f}s"
        )
        
        documents_list = result.get('documents_list')
        if documents_list:
            doc_models = []
            for d in documents_list:
                indices = [
                    DocumentIndexItem(name=item["name"], indexId=item["indexId"], value=item["value"])
                    for item in (d.get("documentIndices") or [])
                ]
                doc_models.append(BatchExtractTemplateDocument(
                    success=d.get('success', True),
                    jobid=d.get('jobid', jobid),
                    name=d.get('name', ''),
                    path=d.get('path', ''),
                    IndicesCount=d.get('IndicesCount', '0'),
                    docTypeId=d.get('docTypeId'),
                    document_type=d.get('document_type'),
                    documentIndices=indices,
                    append=d.get('append'),
                    delete_images=d.get('delete_images'),
                    validation_passed=d.get('validation_passed'),
                    message=d.get('message'),
                    timestamp=d.get('timestamp', datetime.datetime.now().isoformat())
                ))
            return BatchExtractTemplateResponse(DocumentsFile=DocumentsFile(documents=doc_models))
        # Fallback: single document from result (backward compat)
        message = f"Successfully processed {result.get('successful', 0)} of {result.get('total_files', 0)} files"
        validation_passed = result.get('validation_passed')
        if validation_passed is not None:
            if validation_passed:
                message = f"Successfully processed {result.get('successful', 0)} of {result.get('total_files', 0)} files. All required keys are mapped."
            else:
                missing_keys = result.get('missing_required_keys', [])
                message = (
                    f"Successfully processed {result.get('successful', 0)} of {result.get('total_files', 0)} files. "
                    f"{len(missing_keys) if missing_keys else 0} required key(s) are missing: "
                    f"{', '.join(missing_keys) if missing_keys else 'N/A'}"
                )
        doc_indices = result.get('document_indices') or []
        document_indices_list = [
            DocumentIndexItem(name=item["name"], indexId=item["indexId"], value=item["value"])
            for item in doc_indices
        ]
        doc_success = result.get('successful', 0) > 0
        doc = BatchExtractTemplateDocument(
            success=doc_success,
            jobid=result.get('jobid', jobid),
            name=result.get('name', ''),
            path=os.path.join(UPLOADS_FOLDER, domain, jobid, '*.*'),
            IndicesCount=result.get('IndicesCount', str(len(doc_indices))),
            docTypeId=result.get('docTypeId'),
            document_type=result.get('document_type'),
            documentIndices=document_indices_list,
            append=result.get('append'),
            delete_images=result.get('delete_images'),
            validation_passed=validation_passed,
            message=message,
            timestamp=datetime.datetime.now().isoformat()
        )
        return BatchExtractTemplateResponse(DocumentsFile=DocumentsFile(documents=[doc]))
    
    except FileNotFoundError as e:
        logging.error(f"JOBID folder not found for batch template extraction: JOBID={jobid}, error={str(e)}", exc_info=True)
        error_msg = str(e)
        if "Input.json" in error_msg:
            message = f"INPUT_JSON_NOT_FOUND: The Input.json file is missing in the JOBID folder '{jobid}' (domain='{domain}'). Please ensure the Input.json file exists in app/data/Workspaces/uploads/{domain}/{jobid}/Input.json with the required fields: scannedFileCount, outputFormat, hasSubFolder, and output."
        else:
            message = f"JOBID_FOLDER_NOT_FOUND: The JOBID folder '{jobid}' was not found. Expected location: app/data/Workspaces/uploads/{domain}/{jobid}/. Please verify: (1) The JOBID folder name is correct, (2) The folder exists in the uploads directory, (3) The folder contains files to process. Error details: {error_msg}"
        _report_batch_template_failed(
            jobid, domain, message, metadata={"exception": "FileNotFoundError"}
        )
        err_doc = BatchExtractTemplateDocument(
            success=False,
            jobid=jobid,
            name='',
            path='',
            IndicesCount='0',
            docTypeId=None,
            document_type=None,
            documentIndices=[],
            append=None,
            delete_images=None,
            validation_passed=None,
            message=message,
            timestamp=datetime.datetime.now().isoformat()
        )
        return BatchExtractTemplateResponse(DocumentsFile=DocumentsFile(documents=[err_doc]))
    except ValueError as e:
        logging.error(f"Invalid Input.json or parameters for batch template extraction: JOBID={jobid}, error={str(e)}", exc_info=True)
        error_msg = str(e)
        if "Input.json" in error_msg or "required field" in error_msg.lower():
            message = f"INVALID_INPUT_JSON: The Input.json file in JOBID folder '{jobid}' is invalid or missing required fields. Error: {error_msg}. Please ensure Input.json contains all required fields: 'scannedFileCount' (integer), 'outputFormat' (string: pdf, jpg, png, etc.), 'hasSubFolder' (boolean), and 'output' (string). The file must be valid JSON format."
        elif "extraction_type" in error_msg.lower():
            message = f"INVALID_EXTRACTION_TYPE: {error_msg}. Valid extraction types are: 'extract-text', 'extract-template', 'extract-summary'."
        else:
            message = f"INVALID_BATCH_REQUEST: Invalid parameters for batch processing JOBID '{jobid}'. Error: {error_msg}. Please verify the JOBID folder structure and Input.json file are correct."
        _report_batch_template_failed(
            jobid, domain, message, metadata={"exception": "ValueError"}
        )
        err_doc = BatchExtractTemplateDocument(
            success=False,
            jobid=jobid,
            name='',
            path='',
            IndicesCount='0',
            docTypeId=None,
            document_type=None,
            documentIndices=[],
            append=None,
            delete_images=None,
            validation_passed=None,
            message=message,
            timestamp=datetime.datetime.now().isoformat()
        )
        return BatchExtractTemplateResponse(DocumentsFile=DocumentsFile(documents=[err_doc]))
    except Exception as e:
        logging.error(f"Error in batch template extraction for JOBID {jobid}: {str(e)}", exc_info=True)
        error_type = "BATCH_PROCESSING_ERROR"
        error_detail = str(e).lower()
        
        if "permission denied" in error_detail or "access denied" in error_detail:
            error_type = "BATCH_PERMISSION_DENIED"
            message = f"{error_type}: Cannot access files in JOBID folder '{jobid}' due to permission restrictions. Please ensure the folder and files have proper read/write permissions. Error: {str(e)}"
        elif "no space left" in error_detail or "disk full" in error_detail:
            error_type = "DISK_FULL"
            message = f"{error_type}: Cannot process batch for JOBID '{jobid}' because the server's disk is full. Please contact the system administrator or try again later."
        elif "timeout" in error_detail or "timed out" in error_detail:
            error_type = "BATCH_PROCESSING_TIMEOUT"
            message = f"{error_type}: Batch processing for JOBID '{jobid}' timed out. The batch may contain too many files or files that are too large. Please try processing fewer files at once or contact support."
        else:
            message = f"{error_type}: Failed to process batch for JOBID '{jobid}'. Error: {str(e)}. Please verify the JOBID folder structure, Input.json file, and file contents are correct. Check server logs for more details."
        _report_batch_template_failed(
            jobid,
            domain,
            message,
            metadata={"exception": type(e).__name__, "errorType": error_type},
        )
        err_doc = BatchExtractTemplateDocument(
            success=False,
            jobid=jobid,
            name='',
            path='',
            IndicesCount='0',
            docTypeId=None,
            document_type=None,
            documentIndices=[],
            append=None,
            delete_images=None,
            validation_passed=None,
            message=message,
            timestamp=datetime.datetime.now().isoformat()
        )
        return BatchExtractTemplateResponse(DocumentsFile=DocumentsFile(documents=[err_doc]))


@app.post("/batch/extract-summary/{jobid}", response_model=BatchProcessingResponse, response_model_exclude_unset=True)
async def batch_extract_summary(
    jobid: str,
    domain: str = Query(..., description="Domain folder name (e.g., '1-2', 'Invoice_01')"),
) -> BatchProcessingResponse:
    """Batch process files in a JOBID folder for summary extraction.
    
    Processes all files in the specified JOBID folder, extracts text and generates
    summaries from each file, saves .txt files alongside source files, and creates
    a consolidated {jobid}.json output file at app/data/Workspaces/inputJsonFiles/<domain>/{jobid}.json.
    
    The jobid parameter is the folder name (e.g., "jobid", "bisjobid").
    - Input folder: app/data/Workspaces/uploads/<domain>/{jobid}/
    - Output file: app/data/Workspaces/inputJsonFiles/<domain>/{jobid}.json
    - JSON contains: "jobid": "{jobid}" (the actual folder name)
    
    Each folder should contain an Input.json file with metadata about the files.
    
    Args:
        jobid: The folder name which serves as the JOBID (e.g., "jobid", "bisjobid").
              This folder name is used for:
              - Finding the input folder
              - Creating output filename: {jobid}.json
              - Setting "jobid" field in JSON output
    
    Returns:
        BatchProcessingResponse: Processing results with file-by-file details
                                including summaries.
    
    Raises:
        HTTPException: Not used for standard batch failures; returns 200 with success False.
    """
    domain = _sanitize_domain(domain)
    start_time = time.time()
    logging.info(f"Starting batch summary extraction for JOBID: {jobid}, domain: {domain}")
    
    try:
        from services.batch_processor import process_jobid
        
        lock_key = _normalize_jobid_for_lock(jobid)
        async with _jobid_locks_mutex:
            if lock_key not in _jobid_locks:
                _jobid_locks[lock_key] = asyncio.Lock()
            jobid_lock = _jobid_locks[lock_key]
        async with jobid_lock:
            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(
                _batch_executor,
                lambda j=jobid, d=domain: process_jobid(j, 'extract-summary', domain=d)
            )
        
        # Convert file results to Pydantic models
        file_results = []
        for file_result in result.get('files', []):
            text = None
            accuracy = None
            if file_result.get('extraction'):
                ext_data = file_result['extraction']
                text = ext_data.get('text', '')
                accuracy = ext_data.get('accuracy', 0.0)
            
            file_results.append(FileProcessingResult(
                filename=file_result.get('filename', ''),
                text=text,
                accuracy=accuracy,
                txt_file=file_result.get('txt_file')
            ))
        
        processing_time = time.time() - start_time
        
        logging.info(
            f"Batch summary extraction completed for JOBID {jobid}: "
            f"successful={result.get('successful', 0)}, "
            f"failed={result.get('failed', 0)}, "
            f"total={result.get('total_files', 0)}, "
            f"summary_generated={'Yes' if result.get('summary') else 'No'}, "
            f"processing_time={processing_time:.2f}s"
        )
        
        default_msg = f"Successfully processed {result.get('successful', 0)} of {result.get('total_files', 0)} files"
        successful = result.get('successful', 0)
        return BatchProcessingResponse(
            success=successful > 0,
            jobid=result.get('jobid', jobid),
            summary=result.get('summary'),
            output_file=result.get('output_file', ''),
            raw_text=result.get('raw_text'),
            raw_text_file=result.get('raw_text_file'),
            files=file_results,
            message=result.get('message', default_msg),
            timestamp=datetime.datetime.now().isoformat()
        )
    
    except FileNotFoundError as e:
        logging.error(f"JOBID folder not found for batch summary extraction: JOBID={jobid}, error={str(e)}", exc_info=True)
        error_msg = str(e)
        if "Input.json" in error_msg:
            return _batch_processing_failure(
                jobid,
                f"INPUT_JSON_NOT_FOUND: The Input.json file is missing in the JOBID folder '{jobid}' (domain='{domain}'). Each JOBID folder must contain an Input.json file with processing metadata. Please ensure the Input.json file exists in app/data/Workspaces/uploads/{domain}/{jobid}/Input.json with the required fields: scannedFileCount, outputFormat, hasSubFolder, and output.",
            )
        return _batch_processing_failure(
            jobid,
            f"JOBID_FOLDER_NOT_FOUND: The JOBID folder '{jobid}' was not found. Expected location: app/data/Workspaces/uploads/{domain}/{jobid}/. Please verify: (1) The JOBID folder name is correct, (2) The folder exists in the uploads directory, (3) The folder contains files to process. Error details: {error_msg}",
        )
    except ValueError as e:
        logging.error(f"Invalid Input.json or parameters for batch summary extraction: JOBID={jobid}, error={str(e)}", exc_info=True)
        error_msg = str(e)
        if "Input.json" in error_msg or "required field" in error_msg.lower():
            return _batch_processing_failure(
                jobid,
                f"INVALID_INPUT_JSON: The Input.json file in JOBID folder '{jobid}' is invalid or missing required fields. Error: {error_msg}. Please ensure Input.json contains all required fields: 'scannedFileCount' (integer), 'outputFormat' (string: pdf, jpg, png, etc.), 'hasSubFolder' (boolean), and 'output' (string). The file must be valid JSON format.",
            )
        if "extraction_type" in error_msg.lower():
            return _batch_processing_failure(
                jobid,
                f"INVALID_EXTRACTION_TYPE: {error_msg}. Valid extraction types are: 'extract-text', 'extract-template', 'extract-summary'.",
            )
        return _batch_processing_failure(
            jobid,
            f"INVALID_BATCH_REQUEST: Invalid parameters for batch processing JOBID '{jobid}'. Error: {error_msg}. Please verify the JOBID folder structure and Input.json file are correct.",
        )
    except Exception as e:
        logging.error(f"Error in batch summary extraction for JOBID {jobid}: {str(e)}", exc_info=True)
        error_type = "BATCH_PROCESSING_ERROR"
        error_detail = str(e).lower()
        if "permission denied" in error_detail or "access denied" in error_detail:
            error_type = "BATCH_PERMISSION_DENIED"
            detail_msg = f"{error_type}: Cannot access files in JOBID folder '{jobid}' due to permission restrictions. Please ensure the folder and files have proper read/write permissions. Error: {str(e)}"
        elif "no space left" in error_detail or "disk full" in error_detail:
            error_type = "DISK_FULL"
            detail_msg = f"{error_type}: Cannot process batch for JOBID '{jobid}' because the server's disk is full. Please contact the system administrator or try again later."
        elif "timeout" in error_detail or "timed out" in error_detail:
            error_type = "BATCH_PROCESSING_TIMEOUT"
            detail_msg = f"{error_type}: Batch processing for JOBID '{jobid}' timed out. The batch may contain too many files or files that are too large. Please try processing fewer files at once or contact support."
        else:
            detail_msg = f"{error_type}: Failed to process batch for JOBID '{jobid}'. Error: {str(e)}. Please verify the JOBID folder structure, Input.json file, and file contents are correct. Check server logs for more details."
        return _batch_processing_failure(jobid, detail_msg)


@app.post("/batch/process-folder", response_model=FolderProcessResponse, response_model_exclude_unset=True)
async def batch_process_folder(
    request: FolderProcessRequest,
    auth_token: str = Depends(get_validated_auth_token),
) -> FolderProcessResponse:
    """Process all files in a folder file-wise (not combined).
    
    Processes each file individually, extracting text and generating summaries
    for each file separately. Saves output files as {filename}_text.txt and
    {filename}_summary.txt in the same folder as the input files.
    
    Unlike other batch endpoints that combine all files, this endpoint processes
    each file independently and generates separate text and summary files for each.
    
    Args:
        request: FolderProcessRequest containing the folder_path to process.
    
    Returns:
        FolderProcessResponse: Processing results with file-wise data including
                              text and summary for each file.
    
    Raises:
        HTTPException: 401 if authentication fails (via dependency).
    """
    start_time = time.time()
    folder_path = request.folder_path
    logging.info(f"Starting file-wise folder processing for folder: {folder_path}")
    
    try:
        from services.batch_processor import BatchProcessor
        
        def _sync_process_folder_filewise():
            batch_processor = BatchProcessor()
            return batch_processor.process_folder_filewise(folder_path, summary=request.summary)
        
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(_batch_executor, _sync_process_folder_filewise)
        
        # Convert file results to Pydantic models (no text, summary, or accuracy in response)
        file_results = []
        for file_result in result.get('files', []):
            file_results.append(FileWiseSummaryResult(
                filename=file_result.get('filename', ''),
                text_file=file_result.get('text_file'),
                summary_file=file_result.get('summary_file'),
                status=file_result.get('status', 'failed'),
                error=file_result.get('error')
            ))
        
        processing_time = time.time() - start_time
        
        successful = result.get('successful', 0)
        total_files = result.get('total_files', 0)
        failed = result.get('failed', 0)
        
        logging.info(
            f"File-wise folder processing completed for {folder_path}: "
            f"successful={successful}, "
            f"failed={failed}, "
            f"total={total_files}, "
            f"processing_time={processing_time:.2f}s"
        )
        
        # success is False when we had files but all failed; otherwise True
        all_failed = total_files > 0 and successful == 0
        success = not all_failed
        if all_failed:
            message = f"Processed 0 of {total_files} files (all failed)"
        elif failed == 0:
            message = f"Successfully processed {successful} of {total_files} files"
        else:
            message = f"Processed {successful} of {total_files} files successfully ({failed} failed)"
        return FolderProcessResponse(
            success=success,
            folder_path=result.get('folder_path', folder_path),
            total_files=total_files,
            successful=successful,
            failed=failed,
            processing_time=result.get('processing_time', processing_time),
            files=file_results,
            message=message,
            timestamp=datetime.datetime.now().isoformat()
        )
    
    except FileNotFoundError as e:
        logging.error(f"Folder not found for file-wise processing: folder_path={folder_path}, error={str(e)}", exc_info=True)
        elapsed = time.time() - start_time
        return _folder_process_failure(
            folder_path,
            f"FOLDER_NOT_FOUND: The folder was not found or is not accessible. Path: '{folder_path}'. Error: {str(e)}. Please verify the path exists and the service has permission to read it.",
            processing_time=elapsed,
        )
    except ValueError as e:
        logging.error(f"Invalid folder path for file-wise processing: folder_path={folder_path}, error={str(e)}", exc_info=True)
        elapsed = time.time() - start_time
        return _folder_process_failure(
            folder_path,
            f"INVALID_FOLDER_PATH: The folder path is invalid. Path: '{folder_path}'. Error: {str(e)}. Please provide a valid folder path.",
            processing_time=elapsed,
        )
    except Exception as e:
        logging.error(f"Error in file-wise folder processing for {folder_path}: {str(e)}", exc_info=True)
        elapsed = time.time() - start_time
        return _folder_process_failure(
            folder_path,
            f"FOLDER_PROCESSING_ERROR: Failed to process folder '{folder_path}'. Error: {str(e)}. Please check server logs for details.",
            processing_time=elapsed,
        )


@app.get("/metrics")
async def get_metrics() -> Dict[str, Any]:
    """Get system metrics from extraction history.
    
    Calculates comprehensive aggregate statistics from the extraction_history.csv file,
    including total extractions, success/failure rates, average accuracy, processing times,
    method distribution, document type distribution, and text extraction statistics.
    
    Returns:
        Dict[str, Any]: Metrics dictionary containing:
            - total_extractions: Total number of extractions performed
            - successful_extractions: Number of successful extractions
            - failed_extractions: Number of failed extractions
            - success_rate: Percentage of successful extractions
            - average_accuracy: Average accuracy score across all extractions
            - average_time: Average total processing time in seconds
            - average_words_per_extraction: Average words extracted per document
            - average_characters_per_extraction: Average characters extracted per document
            - total_words_extracted: Total words extracted across all documents
            - total_characters_extracted: Total characters extracted across all documents
            - extraction_methods: Dictionary of method names and their usage counts
            - document_types: Dictionary of document types and their occurrence counts
            - latest_extraction: Timestamp of the most recent extraction
    
    Raises:
        HTTPException: 500 if an error occurs reading or processing metrics.
    """
    try:
        logging.debug("Metrics endpoint accessed")
        
        # Get project root directory (parent of api directory)
        try:
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            csv_file = os.path.join(project_root, 'extraction_history.csv')
        except Exception as e:
            logging.error(f"Error determining project root for metrics: {str(e)}", exc_info=True)
            raise HTTPException(
                status_code=500,
                detail=f"Error accessing metrics file: {str(e)}"
            )
        
        if not os.path.exists(csv_file):
            logging.info("Metrics requested but extraction_history.csv does not exist")
            return {
                "message": "No extraction history available",
                "total_extractions": 0
            }
        
        # Check file permissions
        if not os.access(csv_file, os.R_OK):
            logging.error(f"Metrics file exists but is not readable: {csv_file}")
            raise HTTPException(
                status_code=500,
                detail="METRICS_FILE_PERMISSION_DENIED: The extraction history CSV file exists but cannot be read due to permission restrictions. Please contact the system administrator to fix file permissions for extraction_history.csv. The file should have read permissions for the application."
            )
        
        try:
            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(_batch_executor, lambda: _sync_compute_metrics(csv_file))
            return result
        except (IOError, OSError) as e:
            logging.error(f"Error reading metrics file {csv_file}: {str(e)}", exc_info=True)
            error_type = "METRICS_FILE_READ_ERROR"
            error_detail = str(e).lower()
            if "permission denied" in error_detail or "access denied" in error_detail:
                error_type = "METRICS_FILE_PERMISSION_DENIED"
                detail_msg = f"{error_type}: Cannot read the extraction history CSV file due to permission restrictions. Error: {str(e)}. Please contact the system administrator to fix file permissions."
            elif "no such file" in error_detail or "file not found" in error_detail:
                error_type = "METRICS_FILE_NOT_FOUND"
                detail_msg = f"{error_type}: The extraction history CSV file was not found at the expected location. Error: {str(e)}. This may indicate the file was moved or deleted."
            else:
                detail_msg = f"{error_type}: Failed to read the extraction history CSV file. Error: {str(e)}. Please check file permissions and ensure the file is accessible."
            raise HTTPException(status_code=500, detail=detail_msg)
        except csv.Error as e:
            logging.error(f"CSV parsing error in metrics file {csv_file}: {str(e)}", exc_info=True)
            raise HTTPException(
                status_code=500,
                detail=f"METRICS_FILE_CORRUPTED: The extraction history CSV file appears to be corrupted or has invalid format. Error: {str(e)}. The file may have been manually edited incorrectly or damaged. Please check the file format or contact support to regenerate the metrics file."
            )
    
    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"Unexpected error in metrics endpoint: {type(e).__name__}: {str(e)}", exc_info=True)
        error_type = "METRICS_CALCULATION_ERROR"
        error_detail = str(e).lower()
        
        if "memory" in error_detail or "out of memory" in error_detail:
            error_type = "METRICS_MEMORY_ERROR"
            detail_msg = f"{error_type}: Insufficient memory to calculate metrics. The extraction history file may be too large. Please contact support or try again later."
        elif "import" in error_detail or "module" in error_detail:
            error_type = "MISSING_DEPENDENCY"
            detail_msg = f"{error_type}: A required Python module is missing for metrics calculation. Error: {str(e)}. This is a server configuration issue."
        else:
            detail_msg = f"{error_type}: An unexpected error occurred while calculating metrics. Error type: {type(e).__name__}, Error: {str(e)}. Please check server logs for more details or contact support."
        
        raise HTTPException(status_code=500, detail=detail_msg)


def _sync_list_templates(auth_token: str) -> Dict[str, Any]:
    """Load templates and keys in a thread. Returns dict with templates, total_count."""
    try:
        load_templates(auth_token=auth_token)
    except Exception:
        pass
    if not TEMPLATES:
        return {"templates": {}, "total_count": 0}

    template_items = list(TEMPLATES.items())
    templates_with_keys = {}
    for doc_type, template_data in template_items:
        keys_data = get_template_keys(doc_type, auth_token)
        template = template_data.copy()
        template["keys"] = [
            {"id": key.get("id", ""), "name": key.get("name", ""), "required": key.get("required", False)}
            for key in keys_data
            if isinstance(key, dict)
        ]
        templates_with_keys[doc_type] = template
    return {"templates": templates_with_keys, "total_count": len(template_items)}


def _sync_get_template(template_id: str, auth_token: str) -> Optional[Dict[str, Any]]:
    """Load template by ID in a thread. Returns dict for TemplateDetailResponse or None if not found."""
    try:
        load_templates(auth_token=auth_token)
    except Exception:
        pass
    template_result = get_template_by_id(template_id)
    if template_result is None:
        return None
    document_type, template = template_result
    if not isinstance(template, dict):
        raise ValueError("Invalid template data")
    keys_data = get_template_keys(document_type, auth_token)
    keys = [
        {"id": key.get("id", ""), "name": key.get("name", ""), "required": key.get("required", False)}
        for key in keys_data
        if isinstance(key, dict)
    ]
    return {
        "document_type": document_type,
        "document_type_id": template.get("id"),
        "description": template.get("description", ""),
        "keys": keys
    }


# ==================== TEMPLATE MANAGEMENT ENDPOINTS ====================

@app.get("/templates", response_model=TemplateListResponse)
async def list_templates(auth_token: str = Depends(get_validated_auth_token)) -> TemplateListResponse:
    """Get all available document templates.
    
    Retrieves all document templates from the templates.json file.
    Templates are reloaded before returning to ensure latest data.
    
    Returns:
        TemplateListResponse: List of all templates with their descriptions
                             and keys, plus total count and timestamp.
                             
    Raises:
        HTTPException: 401 if authentication fails (via dependency).
    """
    try:
        logging.debug("List templates endpoint accessed")
        loop = asyncio.get_running_loop()
        data = await loop.run_in_executor(_batch_executor, lambda tok=auth_token: _sync_list_templates(tok))
        if data["total_count"] == 0:
            logging.debug("No templates found after reload")
        else:
            logging.debug(f"Templates reloaded, found {data['total_count']} templates")
        logging.info(f"List templates request completed successfully: {data['total_count']} templates found")
        return TemplateListResponse(
            success=True,
            templates=data["templates"],
            total_count=data["total_count"],
            timestamp=datetime.datetime.now().isoformat()
        )
    except Exception as e:
        logging.error(f"Unexpected error listing templates: {type(e).__name__}: {str(e)}", exc_info=True)
        error_type = "TEMPLATE_LIST_ERROR"
        error_detail = str(e).lower()
        
        if "connection" in error_detail or "timeout" in error_detail or "network" in error_detail:
            error_type = "TEMPLATE_SERVICE_UNAVAILABLE"
            detail_msg = f"{error_type}: Cannot list templates because the template service is unavailable. Error: {str(e)}. The external document metadata service may be down or unreachable. Please try again later or contact support."
        elif "authentication" in error_detail or "auth" in error_detail or "401" in error_detail or "403" in error_detail:
            error_type = "TEMPLATE_AUTHENTICATION_ERROR"
            detail_msg = f"{error_type}: Authentication failed when accessing the template service. Error: {str(e)}. Please check authentication credentials in server configuration or contact support."
        elif "import" in error_detail or "module" in error_detail:
            error_type = "MISSING_DEPENDENCY"
            detail_msg = f"{error_type}: A required Python module is missing for template operations. Error: {str(e)}. This is a server configuration issue."
        else:
            detail_msg = f"{error_type}: An unexpected error occurred while listing templates. Error type: {type(e).__name__}, Error: {str(e)}. Please try again later or contact support if the issue persists."
        
        return TemplateListResponse(
            success=False,
            templates={},
            total_count=0,
            timestamp=datetime.datetime.now().isoformat(),
            message=detail_msg,
        )


@app.get("/templates/{template_id}", response_model=TemplateDetailResponse)
async def get_template(
    template_id: str,
    auth_token: str = Depends(get_validated_auth_token),
) -> TemplateDetailResponse:
    """Get a specific template by template ID.
    
    Retrieves details for a single document template including its
    description and extraction keys using the template ID.
    
    Args:
        template_id: The template ID (e.g., '2' for invoice, '3' for prescription).
                    Use GET /templates to see all available templates with their IDs.
    
    Returns:
        TemplateDetailResponse: Template details including description and keys.
                               
    Raises:
        HTTPException: 401 if authentication fails (via dependency).
    """
    try:
        logging.debug(f"Get template endpoint accessed for template_id: {template_id}")
        
        if not template_id or not isinstance(template_id, str):
            logging.warning(f"Get template request rejected: invalid template_id parameter: {template_id}")
            return _template_detail_failure(
                f"INVALID_TEMPLATE_ID_PARAMETER: The template_id parameter must be a non-empty string. Received: {type(template_id).__name__} with value '{template_id}'. Please provide a valid template ID (e.g., '1', '2', '3'). Use GET /templates to see all available templates with their IDs."
            )
        
        template_id = template_id.strip()
        
        if not template_id:
            logging.warning("Get template request rejected: template_id is empty after normalization")
            return _template_detail_failure(
                "TEMPLATE_ID_EMPTY: The template_id parameter cannot be empty or contain only whitespace. Please provide a valid template ID (e.g., '1', '2', '3'). Use GET /templates to see all available templates with their IDs."
            )
        
        loop = asyncio.get_running_loop()
        try:
            data = await loop.run_in_executor(
                _batch_executor, lambda tid=template_id, tok=auth_token: _sync_get_template(tid, tok)
            )
        except ValueError as e:
            logging.error(f"Template with ID '{template_id}' is invalid: {str(e)}", exc_info=True)
            return _template_detail_failure(
                f"INVALID_TEMPLATE_DATA: Template data for ID '{template_id}' is in an invalid format. This may indicate corrupted template data or a template service issue. Please try reloading templates or contact support."
            )
        
        if data is None:
            available_ids = []
            for doc_type, template_data in TEMPLATES.items():
                if isinstance(template_data, dict):
                    tid = template_data.get("id")
                    if tid:
                        available_ids.append(str(tid))
            error_msg = f"TEMPLATE_NOT_FOUND: Template with ID '{template_id}' was not found."
            if available_ids:
                available_list = ', '.join(available_ids[:10])
                more_info = f" (and {len(available_ids) - 10} more)" if len(available_ids) > 10 else ""
                error_msg += f" Available template IDs: {available_list}{more_info}."
            else:
                error_msg += " No templates are currently available. This may indicate the template service is unavailable or not configured."
            error_msg += " Use GET /templates to see all available templates with their IDs and names."
            logging.warning(f"Get template request failed: template ID '{template_id}' not found.")
            return _template_detail_failure(error_msg)
        
        keys = [
            TemplateKeyInfo(id=k.get("id", ""), name=k.get("name", ""), required=k.get("required", False))
            for k in data["keys"]
        ]
        logging.info(f"Get template request completed successfully for ID: {template_id} (document_type: {data['document_type']})")
        return TemplateDetailResponse(
            success=True,
            document_type=data["document_type"],
            document_type_id=data["document_type_id"],
            description=data["description"],
            keys=keys,
            timestamp=datetime.datetime.now().isoformat()
        )
    except Exception as e:
        logging.error(f"Unexpected error getting template with ID '{template_id}': {type(e).__name__}: {str(e)}", exc_info=True)
        error_type = "TEMPLATE_GET_ERROR"
        error_detail = str(e).lower()
        
        if "connection" in error_detail or "timeout" in error_detail or "network" in error_detail:
            error_type = "TEMPLATE_SERVICE_UNAVAILABLE"
            detail_msg = f"{error_type}: Cannot retrieve template with ID '{template_id}' because the template service is unavailable. Error: {str(e)}. The external document metadata service may be down or unreachable. Please try again later or contact support."
        elif "authentication" in error_detail or "auth" in error_detail or "401" in error_detail or "403" in error_detail:
            error_type = "TEMPLATE_AUTHENTICATION_ERROR"
            detail_msg = f"{error_type}: Authentication failed when accessing the template service for template ID '{template_id}'. Error: {str(e)}. Please check authentication credentials in server configuration or contact support."
        elif "import" in error_detail or "module" in error_detail:
            error_type = "MISSING_DEPENDENCY"
            detail_msg = f"{error_type}: A required Python module is missing for template operations. Error: {str(e)}. This is a server configuration issue."
        else:
            detail_msg = f"{error_type}: An unexpected error occurred while getting template with ID '{template_id}'. Error type: {type(e).__name__}, Error: {str(e)}. Please try again later or contact support if the issue persists."
        
        return _template_detail_failure(detail_msg)

