"""Batch processing service for folder-based document extraction.

This module provides batch processing functionality to process multiple files
in JOBID folders, extract text/template/summary, save .txt files, and create
consolidated JOBID.json output files.
"""

import json
import logging
import os
import re
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import requests

from config import (
    EMBEDDED_IMAGES_BASE_FOLDER,
    EMBEDDED_IMAGE_STORE,
    FAILURE_CASES_FOLDER,
    INPUT_JSON_FILES_FOLDER,
    MAX_FILE_SIZE_MB,
    UPLOADS_FOLDER,
)

# Same as single-file extraction API and utils.file_utils.is_supported_file
BATCH_ALLOWED_EXTENSIONS = frozenset(
    {"pdf", "docx", "jpg", "jpeg", "png", "bmp", "gif", "webp", "tif", "tiff"}
)
_SUPPORTED_EXT_LIST = ", ".join(sorted(BATCH_ALLOWED_EXTENSIONS))


def _batch_file_extension_missing_message(filename: str) -> str:
    return (
        f"FILE_EXTENSION_MISSING: The file '{filename}' does not have a file extension. "
        f"Please ensure your file has an extension (e.g., .pdf, .docx, .jpg). Supported formats: {_SUPPORTED_EXT_LIST}. "
        "If your file has an extension, make sure it's not hidden or truncated."
    )


def _batch_unsupported_type_message(ext: str, extraction_type: str) -> str:
    if extraction_type == "extract-template":
        return (
            f"UNSUPPORTED_FILE_TYPE: The file type '{ext}' is not supported for template extraction. "
            f"Supported file formats are: {_SUPPORTED_EXT_LIST}. Please convert your file to one of these formats or upload a file with a supported extension. "
            "Note: File extensions are case-insensitive (e.g., .PDF, .pdf, .Pdf are all accepted)."
        )
    if extraction_type == "extract-summary":
        return (
            f"UNSUPPORTED_FILE_TYPE: The file type '{ext}' is not supported for summary extraction. "
            f"Supported file formats are: {_SUPPORTED_EXT_LIST}. Please convert your file to one of these formats or upload a file with a supported extension. "
            "Note: File extensions are case-insensitive (e.g., .PDF, .pdf, .Pdf are all accepted)."
        )
    return (
        f"UNSUPPORTED_FILE_TYPE: The file type '{ext}' is not supported. Supported file formats are: {_SUPPORTED_EXT_LIST}. "
        "Please convert your file to one of these formats or upload a file with a supported extension. "
        "Note: File extensions are case-insensitive (e.g., .PDF, .pdf, .Pdf are all accepted)."
    )


def _batch_file_too_large_message(filename: str, size_mb: float, extraction_type: str) -> str:
    if extraction_type == "extract-template":
        return (
            f"FILE_TOO_LARGE: The file '{filename}' is {size_mb:.1f}MB, which exceeds the maximum allowed size of "
            f"{MAX_FILE_SIZE_MB}MB for template extraction. Please compress the file, split it into smaller files, or use a file with less content. "
            "For PDFs, consider reducing image quality or removing unnecessary pages. For images, consider resizing or compressing before upload."
        )
    if extraction_type == "extract-summary":
        return (
            f"FILE_TOO_LARGE: The file '{filename}' is {size_mb:.1f}MB, which exceeds the maximum allowed size of "
            f"{MAX_FILE_SIZE_MB}MB for summary extraction. Please compress the file, split it into smaller files, or use a file with less content. "
            "For PDFs, consider reducing image quality or removing unnecessary pages. For images, consider resizing or compressing before upload."
        )
    return (
        f"FILE_TOO_LARGE: The file '{filename}' is {size_mb:.1f}MB, which exceeds the maximum allowed size of {MAX_FILE_SIZE_MB}MB. "
        "Please compress the file, split it into smaller files, or use a file with less content. For PDFs, consider reducing image quality or removing unnecessary pages. "
        "For images, consider resizing or compressing before upload."
    )


def _batch_empty_file_message(filename: str, extraction_type: str) -> str:
    if extraction_type == "extract-template":
        return (
            f"EMPTY_FILE: The file '{filename}' is empty (0 bytes). Please upload a file that contains content. "
            "Empty files cannot be processed for template-based extraction."
        )
    if extraction_type == "extract-summary":
        return (
            f"EMPTY_FILE: The file '{filename}' is empty (0 bytes). Please upload a file that contains content. "
            "Empty files cannot be processed for summary extraction."
        )
    return (
        f"EMPTY_FILE: The file '{filename}' is empty (0 bytes). Please upload a file that contains content. "
        "Empty files cannot be processed for text extraction."
    )


def _normalize_pdf_password_error_message(filename: str, raw: str) -> str:
    """Map PDFium/password errors to the same user-facing message as /extract-text."""
    detail = (raw or "").lower()
    if "incorrect password" in detail or "password error" in detail:
        return (
            f"PDF_PASSWORD_REQUIRED: The file '{filename}' is password-protected or requires a password to open. "
            "Please remove the PDF password or upload an unencrypted copy and try again."
        )
    return raw


from services.ai import (
    detect_document_type,
    extract_dynamic_key_value_pairs,
    extract_structured_data,
    get_last_dynamic_extraction_meta,
    get_last_structured_extraction_meta,
    summarize_text,
)
from services.extraction import (
    process_docx_hybrid,
    process_image_hybrid,
    process_pdf_hybrid_enhanced,
)
from services.status_constants import BatchStatus, ServiceName
from services.status_context import StatusContext, reset_status_context, set_status_context
from services.status_reporter import report_batch_status, report_from_context
from services.template import (
    get_doc_type_id,
    get_template_description,
    get_template_keys,
    get_template_key_names,
    load_templates,
)
from utils import (
    apply_empty_field_handling_to_document_indices,
    ensure_directory_exists,
    get_file_extension,
    is_extraction_error,
    is_supported_file,
    parse_extraction_error_reason,
    validate_required_keys,
)
from utils.logging_utils import log_extraction_details


def _format_index_value(value: Any) -> str:
    """Format an extracted value for documentIndices[].value (string only)."""
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value).strip() if isinstance(value, str) else str(value)


def _try_parse_json_container(value: Any) -> Any:
    """Best-effort parse for JSON-looking string containers."""
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text or text[0] not in "[{":
        return value
    try:
        return json.loads(text)
    except Exception:
        return value


def _is_list_of_dicts(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(isinstance(v, dict) for v in value)


def _is_scalar_list(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(not isinstance(v, (dict, list)) for v in value)


def _normalize_line_items_rowwise(
    structured_data: Optional[Dict[str, Any]],
    template_key_names: List[str],
) -> Optional[Dict[str, Any]]:
    """
    Normalize list-like line item fields into a row-wise nested model.

    This is generic and template-driven:
    - No document-type specific hardcoding
    - Supports both pre-nested and parallel-array extraction shapes
    """
    if not structured_data or not isinstance(structured_data, dict):
        return structured_data

    parsed_values: Dict[str, Any] = {}
    for key in template_key_names:
        if key in structured_data:
            parsed_values[key] = _try_parse_json_container(structured_data.get(key))

    # Case 1: already nested (list of dicts). Keep as is.
    nested_key = next((k for k, v in parsed_values.items() if _is_list_of_dicts(v)), None)
    if nested_key:
        structured_data[nested_key] = parsed_values[nested_key]
        return structured_data

    # Case 2: parallel scalar arrays; convert to row-wise objects.
    scalar_list_keys = [k for k, v in parsed_values.items() if _is_scalar_list(v)]
    if not scalar_list_keys:
        return structured_data

    max_rows = max(len(parsed_values[k]) for k in scalar_list_keys)
    if max_rows <= 0:
        return structured_data

    row_items: List[Dict[str, Any]] = []
    for i in range(max_rows):
        row: Dict[str, Any] = {}
        for key in scalar_list_keys:
            values = parsed_values[key]
            row[key] = values[i] if i < len(values) else None
        row_items.append(row)

    # Prefer existing template keys for container field name.
    if "item_description" in template_key_names:
        container_key = "item_description"
    elif "line_items" in template_key_names:
        container_key = "line_items"
    else:
        container_key = scalar_list_keys[0]

    structured_data[container_key] = row_items

    # Keep response consistent with existing behavior:
    # nested container holds rows; sibling line-item columns become empty.
    for key in scalar_list_keys:
        if key != container_key:
            structured_data[key] = None

    return structured_data


class BatchProcessor:
    """Service class for batch processing of documents in JOBID folders.
    
    Handles reading Input.json files, recursively processing files,
    performing extraction operations, saving .txt files, and creating
    consolidated JOBID.json output files.
    """
    
    def __init__(self):
        """Initialize BatchProcessor."""
        self.logger = logging.getLogger(__name__)
    
    def process_jobid(
        self,
        jobid: str,
        extraction_type: str,
        domain: str,
        auth_token: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Process all files in a JOBID folder.
        
        Main entry point for batch processing. Reads Input.json, finds all
        files to process, performs extraction, saves .txt files, and creates
        {jobid}.json output file in inputJsonFiles folder.
        
        The jobid parameter is the folder name (e.g., "jobid", "bisjobid").
        The output JSON file will be named {jobid}.json and will contain
        "jobid": "{jobid}" field with the actual folder name.
        
        Args:
            jobid: The folder name which serves as the JOBID (e.g., "jobid", "bisjobid").
                  This will be used for:
                  - Finding the folder: app/data/Workspaces/uploads/<domain>/{jobid}/
                  - Creating output file: app/data/Workspaces/inputJsonFiles/<domain>/{jobid}.json
                  - Setting "jobid" field in JSON: "jobid": "{jobid}"
            extraction_type: Type of extraction ('extract-text', 'extract-template',
                          or 'extract-summary').
            domain: Domain folder name used to isolate uploads/output (e.g., "1-2").
            auth_token: Optional JWT token for document metadata/template API. Required for
                        'extract-template' to fetch template keys.
        
        Returns:
            Dict[str, Any]: Processing results with file results, statistics,
                          and output file path.
        
        Raises:
            FileNotFoundError: If JOBID folder or Input.json doesn't exist.
            ValueError: If Input.json is invalid or extraction_type is invalid.
        """
        start_time = datetime.now()
        self.logger.info(
            f"Starting batch processing for JOBID: {jobid}, "
            f"extraction_type: {extraction_type}"
        )

        report_template_status = extraction_type == "extract-template"
        status_ctx_token = None
        if report_template_status:
            status_ctx_token = set_status_context(
                StatusContext(jobid=jobid, domain=domain, enabled=True)
            )
            report_batch_status(
                jobid,
                domain,
                ServiceName.BATCH_PROCESSOR,
                BatchStatus.BATCH_STARTED,
                message="Batch extract-template started",
                metadata={"extraction_type": extraction_type},
            )

        try:
            return self._process_jobid_body(
                jobid,
                extraction_type,
                domain,
                auth_token,
                start_time,
                report_template_status,
            )
        finally:
            if status_ctx_token is not None:
                reset_status_context(status_ctx_token)

    def _process_jobid_body(
        self,
        jobid: str,
        extraction_type: str,
        domain: str,
        auth_token: Optional[str],
        start_time: datetime,
        report_template_status: bool,
    ) -> Dict[str, Any]:
        """Inner batch processing body (separated for status context cleanup)."""
        # Validate extraction type
        valid_types = ['extract-text', 'extract-template', 'extract-summary']
        if extraction_type not in valid_types:
            raise ValueError(
                f"Invalid extraction_type: {extraction_type}. "
                f"Must be one of: {valid_types}"
            )
        
        # For template extraction, ensure templates are loaded using the caller's auth token
        if extraction_type == 'extract-template' and auth_token:
            try:
                load_templates(auth_token=auth_token)
                if report_template_status:
                    report_batch_status(
                        jobid,
                        domain,
                        ServiceName.TEMPLATE_SERVICE,
                        BatchStatus.TEMPLATES_LOADED,
                        message="Templates loaded",
                    )
            except Exception as e:
                self.logger.error(
                    f"Failed to load templates before batch extract-template for JOBID {jobid}: {str(e)}",
                    exc_info=True,
                )
                if report_template_status:
                    report_batch_status(
                        jobid,
                        domain,
                        ServiceName.TEMPLATE_SERVICE,
                        BatchStatus.TEMPLATES_LOADED,
                        message=f"Template load failed: {e}",
                        metadata={"success": False, "error": str(e)},
                    )

        # Get JOBID folder path (domain isolates parallel tenants)
        jobid_path = os.path.join(UPLOADS_FOLDER, domain, jobid)
        if not os.path.exists(jobid_path):
            raise FileNotFoundError(
                f"JOBID folder not found: {jobid_path}"
            )
        
        # Read Input.json (only at JOBID root; it describes the entire directory).
        # Note: outputFormat is used only for the post-batch FileConvert API call, not to filter files.
        input_json = self.read_input_json(jobid_path)

        if report_template_status:
            report_batch_status(
                jobid,
                domain,
                ServiceName.BATCH_PROCESSOR,
                BatchStatus.INPUT_LOADED,
                message="Input.json loaded",
                metadata={
                    "scannedFileCount": input_json.get("scannedFileCount"),
                    "hasSubFolder": input_json.get(
                        "hasSubFolder", input_json.get("hasSubfolder", False)
                    ),
                },
            )
        
        # Support both hasSubFolder and hasSubfolder
        has_subfolder = input_json.get('hasSubFolder', input_json.get('hasSubfolder', False))
        
        # Same extension + size rules as single-file APIs; list all non-metadata files first
        all_candidate_paths = self.find_all_content_files_for_validation(
            jobid_path, has_subfolder
        )
        max_bytes = MAX_FILE_SIZE_MB * 1024 * 1024

        # TextData root for extracted .txt and raw_text (ensure once, before per-file extraction)
        text_data_root = os.path.join(jobid_path, "TextData")
        ensure_directory_exists(text_data_root)
        
        embedded_images_save_dir: Optional[str] = None
        if EMBEDDED_IMAGE_STORE:
            embedded_images_save_dir = os.path.join(
                EMBEDDED_IMAGES_BASE_FOLDER,
                domain,
                jobid,
                "embedded images",
            )
            try:
                os.makedirs(embedded_images_save_dir, exist_ok=True)
            except OSError as e:
                self.logger.warning(
                    f"Could not create embedded images directory "
                    f"{embedded_images_save_dir}: {e}. Embedded images will not be saved."
                )
                embedded_images_save_dir = None
        
        files_to_process: List[str] = []
        results: List[Dict[str, Any]] = []
        successful = 0
        failed = 0
        
        for file_path in sorted(all_candidate_paths):
            fname = os.path.basename(file_path)
            ext = get_file_extension(file_path)
            if not ext:
                msg = _batch_file_extension_missing_message(fname)
                files_to_process.append(file_path)
                results.append(
                    {
                        "filename": fname,
                        "filepath": file_path,
                        "status": "failed",
                        "error": msg,
                    }
                )
                failed += 1
                continue
            if ext not in BATCH_ALLOWED_EXTENSIONS:
                msg = _batch_unsupported_type_message(ext, extraction_type)
                files_to_process.append(file_path)
                results.append(
                    {
                        "filename": fname,
                        "filepath": file_path,
                        "status": "failed",
                        "error": msg,
                    }
                )
                failed += 1
                continue
            try:
                fsize = os.path.getsize(file_path)
            except OSError as e:
                files_to_process.append(file_path)
                results.append(
                    {
                        "filename": fname,
                        "filepath": file_path,
                        "status": "failed",
                        "error": f"FILE_READ_ERROR: Cannot read file size: {e}",
                    }
                )
                failed += 1
                continue
            if fsize <= 0:
                msg = _batch_empty_file_message(fname, extraction_type)
                files_to_process.append(file_path)
                results.append(
                    {
                        "filename": fname,
                        "filepath": file_path,
                        "status": "failed",
                        "error": msg,
                    }
                )
                failed += 1
                continue
            if fsize > max_bytes:
                fmb = fsize / (1024 * 1024)
                msg = _batch_file_too_large_message(fname, fmb, extraction_type)
                files_to_process.append(file_path)
                results.append(
                    {
                        "filename": fname,
                        "filepath": file_path,
                        "status": "failed",
                        "error": msg,
                    }
                )
                failed += 1
                continue
            
            try:
                text_data_output_dir = self._get_text_data_output_dir(
                    jobid_path, file_path, has_subfolder
                )
                ensure_directory_exists(text_data_output_dir)
                process_type = (
                    "extract-text"
                    if extraction_type in ["extract-template", "extract-summary"]
                    else extraction_type
                )
                result = self.process_file(
                    file_path,
                    extraction_type,
                    process_type=process_type,
                    is_batch=True,
                    text_data_output_dir=text_data_output_dir,
                    auth_token=auth_token,
                    embedded_images_save_dir=embedded_images_save_dir,
                )
                files_to_process.append(file_path)
                results.append(result)
                if result.get("status") == "success":
                    successful += 1
                else:
                    failed += 1
            except Exception as e:
                self.logger.error(
                    f"Error processing file {file_path}: {str(e)}",
                    exc_info=True,
                )
                files_to_process.append(file_path)
                results.append(
                    {
                        "filename": os.path.basename(file_path),
                        "filepath": file_path,
                        "status": "failed",
                        "error": str(e),
                    }
                )
                failed += 1
        
        self.logger.info(
            f"Found {len(all_candidate_paths)} candidate file(s), "
            f"{len(results)} file result(s) (including validation failures) in JOBID: {jobid}"
        )
        
        # For template extraction, perform extraction on combined raw text
        structured_data = None
        document_type = None
        template_detection_confidence = None
        validation_passed = None
        missing_required_keys = None
        validation_details = None
        
        # For summary extraction, perform summarization on combined raw text
        summary = None
        
        if extraction_type == 'extract-template':
            # Group files/results by docid (sub-folder or jobid when no sub-folders)
            docid_to_indices: Dict[str, List[int]] = {}
            for idx, file_path in enumerate(files_to_process):
                file_dir = os.path.dirname(file_path)
                if has_subfolder and file_dir != jobid_path:
                    docid = os.path.basename(file_dir)
                else:
                    docid = jobid
                docid_to_indices.setdefault(docid, []).append(idx)

            documents_list: List[Dict[str, Any]] = []
            current_timestamp_template = datetime.now().isoformat()
            append_flag = input_json.get('append')
            delete_images_flag = input_json.get('delete_images')

            for docid in sorted(docid_to_indices.keys()):
                result_indices = docid_to_indices[docid]
                # Combine text from this docid's results only
                combined_text_parts = []
                for ri in result_indices:
                    r = results[ri]
                    if r.get('status') == 'success' and r.get('extraction'):
                        extracted_text = r['extraction'].get('text', '')
                        if extracted_text:
                            combined_text_parts.append(extracted_text.strip())
                combined_text = "\n\n".join(combined_text_parts)

                doc_document_indices: List[Dict[str, Any]] = []
                doc_type_id_raw: Optional[str] = None
                doc_type_display_name = ""
                doc_structured_data: Optional[Dict[str, Any]] = None
                doc_document_type: Optional[str] = None
                doc_validation_passed: Optional[bool] = None
                doc_missing_required_keys: Optional[List[str]] = None
                doc_mapping_status: str = "success"
                doc_mapping_error: Optional[str] = None
                doc_parse_failed_chunks: List[int] = []
                successful_in_docid = sum(1 for ri in result_indices if results[ri].get('status') == 'success')
                total_in_docid = len(result_indices)

                if combined_text:
                    try:
                        self.logger.info(
                            f"Performing template extraction for docid={docid} "
                            f"({len(combined_text)} characters) for JOBID: {jobid}"
                        )
                        doc_document_type, _ = detect_document_type(combined_text)
                        if report_template_status:
                            report_batch_status(
                                jobid,
                                domain,
                                ServiceName.CLASSIFICATION_SERVICE,
                                BatchStatus.DOCTYPE_CLASSIFIED,
                                message=f"Document type classified for docid {docid}",
                                metadata={
                                    "docid": docid,
                                    "documentType": doc_document_type,
                                },
                            )
                        if doc_document_type and doc_document_type != 'others':
                            try:
                                template_keys = (
                                    get_template_keys(doc_document_type, auth_token)
                                    if auth_token
                                    else []
                                )
                                if report_template_status and template_keys:
                                    report_batch_status(
                                        jobid,
                                        domain,
                                        ServiceName.TEMPLATE_SERVICE,
                                        BatchStatus.KEYS_LOADED,
                                        message=f"Template keys loaded for docid {docid}",
                                        metadata={
                                            "docid": docid,
                                            "keyCount": len(template_keys),
                                        },
                                    )
                                if template_keys:
                                    template_key_names = [k["name"] for k in template_keys]
                                    doc_structured_data = extract_structured_data(
                                        combined_text,
                                        doc_document_type,
                                        template_key_names
                                    )
                                    doc_structured_data = _normalize_line_items_rowwise(
                                        doc_structured_data,
                                        template_key_names,
                                    )
                                    structured_meta = get_last_structured_extraction_meta()
                                    if structured_meta:
                                        doc_mapping_status = structured_meta.get("mapping_status", doc_mapping_status)
                                        doc_mapping_error = structured_meta.get("mapping_error")
                                        doc_parse_failed_chunks.extend(structured_meta.get("parse_failed_chunks", []))
                                    for key in template_keys:
                                        raw_val = doc_structured_data.get(key["name"]) if doc_structured_data else None
                                        val_str = _format_index_value(raw_val)
                                        try:
                                            idx_id = int(str(key.get("index_id", "")).strip())
                                        except (TypeError, ValueError):
                                            self.logger.warning(
                                                "Skipping key '%s' due to invalid index_id '%s'",
                                                key.get("name"),
                                                key.get("index_id"),
                                            )
                                            continue
                                        doc_document_indices.append({
                                            "name": key["name"],
                                            "indexId": idx_id,
                                            "value": val_str
                                        })
                                    if report_template_status:
                                        report_batch_status(
                                            jobid,
                                            domain,
                                            ServiceName.MAPPING_SERVICE,
                                            BatchStatus.KEYS_MAPPED,
                                            message=f"Structured keys mapped for docid {docid}",
                                            metadata={
                                                "docid": docid,
                                                "mappingStatus": doc_mapping_status,
                                                "indicesCount": len(doc_document_indices),
                                            },
                                        )
                                    doc_type_id_raw = get_doc_type_id(doc_document_type)
                                    doc_type_display_name = get_template_description(doc_document_type) or doc_document_type
                            except Exception as e:
                                self.logger.warning(
                                    f"Error extracting structured data for docid {docid}: {str(e)}"
                                )
                        if not doc_structured_data or all(
                            v is None for v in (doc_structured_data or {}).values()
                        ):
                            doc_structured_data = extract_dynamic_key_value_pairs(combined_text)
                            dynamic_meta = get_last_dynamic_extraction_meta()
                            if dynamic_meta:
                                parse_failed = dynamic_meta.get("parse_failed_chunks", [])
                                doc_parse_failed_chunks.extend(parse_failed)
                                if dynamic_meta.get("mapping_status") in ("partial_success", "failed"):
                                    doc_mapping_status = dynamic_meta.get("mapping_status")
                                    doc_mapping_error = dynamic_meta.get("mapping_error")
                            if report_template_status:
                                report_batch_status(
                                    jobid,
                                    domain,
                                    ServiceName.MAPPING_SERVICE,
                                    BatchStatus.KEYS_MAPPED,
                                    message=f"Dynamic keys mapped for docid {docid}",
                                    metadata={
                                        "docid": docid,
                                        "mappingStatus": doc_mapping_status,
                                        "indicesCount": len(doc_document_indices),
                                    },
                                )
                        if doc_document_type in ("others", "unknown") and doc_structured_data:
                            for idx, (key, raw_val) in enumerate(sorted(doc_structured_data.items()), start=1):
                                doc_document_indices.append({
                                    "name": key,
                                    "indexId": idx,
                                    "value": _format_index_value(raw_val)
                                })
                        if doc_document_type and not doc_type_display_name:
                            doc_type_display_name = get_template_description(doc_document_type) or doc_document_type
                        if doc_document_type and doc_type_id_raw is None:
                            doc_type_id_raw = get_doc_type_id(doc_document_type)
                        if not doc_type_display_name:
                            doc_type_display_name = doc_document_type or "Others"
                        if doc_structured_data and doc_document_type and doc_document_type not in ("unknown", "others"):
                            try:
                                doc_validation_passed, doc_missing_required_keys, _ = validate_required_keys(
                                    doc_structured_data,
                                    doc_document_type,
                                    auth_token,
                                )
                                if report_template_status:
                                    if doc_validation_passed:
                                        report_batch_status(
                                            jobid,
                                            domain,
                                            ServiceName.VALIDATION_SERVICE,
                                            BatchStatus.VALIDATED,
                                            message=f"Validation passed for docid {docid}",
                                            metadata={"docid": docid},
                                        )
                                    else:
                                        report_batch_status(
                                            jobid,
                                            domain,
                                            ServiceName.VALIDATION_SERVICE,
                                            BatchStatus.VALIDATION_FAILED,
                                            message=f"Validation failed for docid {docid}",
                                            metadata={
                                                "docid": docid,
                                                "missingKeys": doc_missing_required_keys or [],
                                            },
                                        )
                            except Exception:
                                doc_validation_passed = None
                                doc_missing_required_keys = None
                    except Exception as e:
                        self.logger.error(
                            f"Error in template extraction for docid {docid}: {str(e)}",
                            exc_info=True
                        )
                        doc_type_display_name = "Others"
                        doc_mapping_status = "failed"
                        doc_mapping_error = str(e)

                try:
                    doc_type_id_int = int(doc_type_id_raw) if doc_type_id_raw else None
                except (TypeError, ValueError):
                    doc_type_id_int = None
                doc_document_indices = apply_empty_field_handling_to_document_indices(
                    doc_document_indices
                )
                indices_count_str = str(len(doc_document_indices))
                failed_in_docid = total_in_docid - successful_in_docid
                if total_in_docid == 0:
                    doc_message = "No files were processed for this document scope."
                elif failed_in_docid > 0:
                    first_failed_ri = next(
                        (ri for ri in result_indices if results[ri].get('status') == 'failed'),
                        None
                    )
                    reason = (
                        results[first_failed_ri].get('error', 'Unknown error')
                        if first_failed_ri is not None
                        else 'Unknown error'
                    )
                    doc_message = f"Extraction failed for {failed_in_docid} of {total_in_docid} files: {reason}."
                elif doc_validation_passed is not None:
                    if doc_validation_passed:
                        doc_message = f"Successfully processed {successful_in_docid} of {total_in_docid} files. All required keys are mapped."
                    else:
                        missing_keys = doc_missing_required_keys or []
                        doc_message = (
                            f"Successfully processed {successful_in_docid} of {total_in_docid} files. "
                            f"Required Key is missing. "
                            f"{len(missing_keys)} required key(s) are missing: "
                            f"{', '.join(missing_keys) if missing_keys else 'N/A'}"
                        )
                else:
                    doc_message = f"Successfully processed {successful_in_docid} of {total_in_docid} files."
                if docid == jobid:
                    doc_path = os.path.join(jobid_path, '*.*')
                else:
                    doc_path = os.path.join(jobid_path, docid, '*.*')
                document_obj = {
                    'success': successful_in_docid > 0 if total_in_docid > 0 else False,
                    'jobid': jobid,
                    'name': doc_type_display_name or "Others",
                    'path': doc_path,
                    'IndicesCount': indices_count_str,
                    'docTypeId': doc_type_id_int,
                    'document_type': doc_document_type,
                    'documentIndices': doc_document_indices,
                    'append': append_flag,
                    'delete_images': delete_images_flag,
                    'validation_passed': doc_validation_passed,
                    'message': doc_message,
                    'timestamp': current_timestamp_template
                }
                if doc_mapping_status in ("partial_success", "failed"):
                    parse_chunks = sorted(set(doc_parse_failed_chunks))
                    parse_chunk_msg = (
                        f" parse_failed_chunks={parse_chunks}."
                        if parse_chunks else ""
                    )
                    mapping_note = (
                        f" Mapping note: {doc_mapping_error or 'Mapping failed due to malformed model JSON.'}"
                        f"{parse_chunk_msg}"
                    )
                    document_obj['message'] = (document_obj.get('message') or "").rstrip(".") + "." + mapping_note
                documents_list.append(document_obj)

            if not documents_list:
                raw_count = len(all_candidate_paths)
                if raw_count == 0:
                    inj_msg = (
                        f"No files were found in the JOBID folder for processing. "
                        f"Add files with supported extensions ({_SUPPORTED_EXT_LIST}) or verify the folder paths."
                    )
                else:
                    self.logger.warning(
                        "documents_list empty but candidates exist for JOBID %s; unexpected",
                        jobid,
                    )
                    inj_msg = (
                        f"No document entries were produced for this JOBID. "
                        f"Verify files use supported types ({_SUPPORTED_EXT_LIST})."
                    )
                inj_path = os.path.join(jobid_path, "*.*")
                documents_list.append({
                    'success': False,
                    'jobid': jobid,
                    'name': '',
                    'path': inj_path,
                    'IndicesCount': '0',
                    'docTypeId': None,
                    'document_type': None,
                    'documentIndices': [],
                    'append': append_flag,
                    'delete_images': delete_images_flag,
                    'validation_passed': None,
                    'message': inj_msg,
                    'timestamp': current_timestamp_template,
                })

            # Single-doc vars for backward compat / create_kwargs (create_jobid_json uses documents_list)
            document_indices = documents_list[0]['documentIndices'] if documents_list else []
            structured_data = None
            doc_type_id_raw = str(documents_list[0]['docTypeId']) if documents_list and documents_list[0].get('docTypeId') is not None else None
            doc_type_display_name = documents_list[0]['name'] if documents_list else ""
            indices_count = documents_list[0]['IndicesCount'] if documents_list else "0"
            validation_passed = None
            if documents_list:
                validation_passed = True
                if any(d.get('validation_passed') is False for d in documents_list):
                    validation_passed = False
            document_type = documents_list[0].get('document_type') if documents_list else None
            template_detection_confidence = None
            missing_required_keys = None
            validation_details = None

        elif extraction_type == 'extract-summary':
            # IMPORTANT: Summary is generated from COMBINED raw text (all files together)
            # NOT from individual files. File-wise summaries are NOT generated.
            # Combine all extracted text from successful files (without filename separators)
            # This ensures the summary covers the entire document set as a whole
            combined_text_parts = []
            for result in results:
                if result.get('status') == 'success' and result.get('extraction'):
                    extracted_text = result['extraction'].get('text', '')
                    if extracted_text:
                        combined_text_parts.append(extracted_text.strip())
            
            # Join with double newline for better separation between files
            combined_text = "\n\n".join(combined_text_parts)
            
            if combined_text:
                try:
                    self.logger.info(
                        f"Generating summary from combined text (all files together) "
                        f"({len(combined_text)} characters) for JOBID: {jobid}"
                    )
                    
                    # Generate summary from combined text (NOT per file)
                    # This summary will be at the top level of the response
                    summary = summarize_text(combined_text)
                    
                    # Convert empty string to None for consistency
                    if summary and isinstance(summary, str):
                        summary = summary.strip()
                        if not summary:
                            summary = None
                    
                    if summary:
                        self.logger.info(
                            f"Successfully generated summary for JOBID {jobid} "
                            f"({len(summary)} characters)"
                        )
                    else:
                        self.logger.warning(
                            f"Summary generation returned empty result for JOBID {jobid}"
                        )
                    
                except Exception as e:
                    self.logger.error(
                        f"Error generating summary from combined text: {str(e)}",
                        exc_info=True
                    )
                    summary = None
        
        # Calculate processing time
        processing_time = (datetime.now() - start_time).total_seconds()
        
        # Create JOBID.json output (also creates raw_text.txt in TextData)
        create_kwargs = dict(
            structured_data=structured_data,
            document_type=document_type,
            template_detection_confidence=template_detection_confidence,
            validation_passed=validation_passed,
            missing_required_keys=missing_required_keys,
            validation_details=validation_details,
            summary=summary,
            text_data_root=text_data_root,
            append=input_json.get('append'),
            delete_images=input_json.get('delete_images')
        )
        if extraction_type == 'extract-template':
            create_kwargs['document_indices'] = document_indices
            create_kwargs['doc_type_id_raw'] = doc_type_id_raw
            create_kwargs['doc_type_display_name'] = doc_type_display_name
            create_kwargs['indices_count'] = indices_count
            create_kwargs['documents_list'] = documents_list
        output_info = self.create_jobid_json(
            jobid,
            extraction_type,
            results,
            start_time,
            processing_time,
            domain=domain,
            **create_kwargs
        )

        if report_template_status:
            report_batch_status(
                jobid,
                domain,
                ServiceName.OUTPUT_SERVICE,
                BatchStatus.JSON_SAVED,
                message=f"Output JSON saved for JOBID {jobid}",
                metadata={
                    "outputFile": output_info.get("output_file"),
                    "validationPassed": validation_passed,
                },
            )
        
        # Call FileConvert API if outputFormat requires conversion (not png)
        output_format = input_json.get('outputFormat', '').lower()
        output_value = input_json.get('output', '')
        
        # Normalize format (jpg and jpeg are equivalent)
        if output_format == 'jpg':
            output_format = 'jpeg'
        
        # Check if API call is needed (not png, and is one of: pdf, tiff, jpeg)
        if output_format != 'png' and output_format in ['pdf', 'tiff', 'jpeg']:
            single_value = "true" if (output_value or "").lower() == "single" else "false"
            convert_root = f"/app/data/Workspaces/uploads/{domain}/{jobid}"
            if report_template_status:
                report_batch_status(
                    jobid,
                    domain,
                    ServiceName.OUTPUT_SERVICE,
                    BatchStatus.FILE_CONVERT_STARTED,
                    message=f"Calling FileConvert API for JOBID {jobid}",
                    metadata={
                        "outputFormat": output_format,
                        "output": output_value,
                        "single": single_value,
                        "rootFolder": convert_root,
                    },
                )
            api_result = self.call_file_convert_api(
                jobid=jobid,
                domain=domain,
                output_format=output_format,
                output=output_value
            )
            if report_template_status:
                if api_result.get("success"):
                    report_batch_status(
                        jobid,
                        domain,
                        ServiceName.OUTPUT_SERVICE,
                        BatchStatus.FILE_CONVERT_DONE,
                        message="FileConvert API completed",
                        metadata={
                            "outputFormat": output_format,
                            "response": api_result.get("response"),
                        },
                    )
                else:
                    report_batch_status(
                        jobid,
                        domain,
                        ServiceName.OUTPUT_SERVICE,
                        BatchStatus.FILE_CONVERT_FAILED,
                        message="FileConvert API failed",
                        metadata={
                            "outputFormat": output_format,
                            "error": api_result.get("error", "Unknown error"),
                        },
                    )
            if not api_result.get('success'):
                # Log warning but continue - don't fail the entire job
                self.logger.warning(
                    f"FileConvert API call failed for JOBID {jobid}, "
                    f"but processing will continue. Error: {api_result.get('error', 'Unknown error')}"
                )
        elif output_format == 'png':
            self.logger.info(
                f"Skipping FileConvert API call for JOBID {jobid}: "
                f"outputFormat is 'png' (no conversion needed)"
            )
            if report_template_status:
                report_batch_status(
                    jobid,
                    domain,
                    ServiceName.OUTPUT_SERVICE,
                    BatchStatus.FILE_CONVERT_SKIPPED,
                    message="FileConvert not required for outputFormat png",
                    metadata={"outputFormat": output_format},
                )
        
        # Log completion
        self.logger.info(
            f"Batch processing completed for JOBID {jobid} ({extraction_type}): "
            f"total_files={len(files_to_process)}, "
            f"successful={successful}, "
            f"failed={failed}, "
            f"processing_time={processing_time:.2f}s"
        )

        if report_template_status:
            batch_meta = {
                "successful": successful,
                "failed": failed,
                "totalFiles": len(files_to_process),
                "processingTime": processing_time,
                "validationPassed": validation_passed,
            }
            if successful == 0 and len(files_to_process) > 0:
                report_batch_status(
                    jobid,
                    domain,
                    ServiceName.BATCH_PROCESSOR,
                    BatchStatus.BATCH_FAILED,
                    message=(
                        f"Batch extract-template finished with no successful files "
                        f"for JOBID {jobid}"
                    ),
                    metadata=batch_meta,
                )
            else:
                report_batch_status(
                    jobid,
                    domain,
                    ServiceName.BATCH_PROCESSOR,
                    BatchStatus.BATCH_COMPLETED,
                    message=f"Batch extract-template completed for JOBID {jobid}",
                    metadata=batch_meta,
                )
        
        default_message = f"Successfully processed {successful} of {len(files_to_process)} files"
        result = {
            'jobid': jobid,
            'extraction_type': extraction_type,
            'total_files': len(files_to_process),
            'successful': successful,
            'failed': failed,
            'processing_time': processing_time,
            'output_file': output_info['output_file'],
            'raw_text': output_info['raw_text'],
            'raw_text_file': output_info['raw_text_file'],
            'message': output_info.get('message', default_message),
            'structured_data': structured_data,
            'document_type': document_type,
            'template_detection_confidence': template_detection_confidence,
            'validation_passed': validation_passed,
            'missing_required_keys': missing_required_keys,
            'validation_details': validation_details,
            'summary': summary,
            'files': results
        }
        if extraction_type == 'extract-template':
            result['append'] = output_info.get('append')
            result['delete_images'] = output_info.get('delete_images')
            result['document_indices'] = document_indices
            result['documents_list'] = documents_list
            try:
                result['docTypeId'] = int(doc_type_id_raw) if doc_type_id_raw else None
            except (TypeError, ValueError):
                result['docTypeId'] = None
            result['name'] = doc_type_display_name
            result['IndicesCount'] = indices_count
        return result
    
    def process_folder_filewise(
        self,
        folder_path: str,
        summary: bool = True
    ) -> Dict[str, Any]:
        """Process all files in a folder file-wise (not combined).
        
        Processes each file individually, extracting text and optionally
        generating summaries. When summary is True, saves {filename}_text.txt
        and {filename}_summary.txt; when False, only {filename}_text.txt.
        
        Args:
            folder_path: Path to the folder containing files to process.
            summary: If True, generate summary and create _summary.txt; if False, only extract text and create _text.txt.
        
        Returns:
            Dict[str, Any]: Processing results with file-wise data including:
                - folder_path: The processed folder path
                - total_files: Total candidate files (including failed extension/size validation)
                - successful: Number of successfully processed files
                - failed: Number of failed files
                - processing_time: Total processing time in seconds
                - files: List of file processing results (text_file, summary_file when summary=True)
        
        Raises:
            FileNotFoundError: If folder path doesn't exist.
            ValueError: If folder_path is invalid.
        """
        start_time = datetime.now()
        self.logger.info(
            f"Starting file-wise folder processing for folder: {folder_path}"
        )
        
        # Validate folder path
        if not os.path.exists(folder_path):
            raise FileNotFoundError(
                f"Folder not found: {folder_path}"
            )
        
        if not os.path.isdir(folder_path):
            raise ValueError(
                f"Path is not a directory: {folder_path}"
            )
        
        # All non-metadata files in folder root (same extension/size rules as JOBID batch)
        files_to_process = self._find_files_in_folder(
            folder_path, '', require_supported=False
        )
        max_bytes = MAX_FILE_SIZE_MB * 1024 * 1024
        folder_validation_type = "extract-text"
        
        self.logger.info(
            f"Found {len(files_to_process)} file(s) in folder: {folder_path}"
        )
        
        if not files_to_process:
            self.logger.warning(f"No files found in folder: {folder_path}")
            return {
                'folder_path': folder_path,
                'total_files': 0,
                'successful': 0,
                'failed': 0,
                'processing_time': 0.0,
                'files': []
            }
        
        # Output directory for .txt files: {folder_path}/TextData
        text_data_dir = os.path.join(folder_path, 'TextData')
        try:
            os.makedirs(text_data_dir, exist_ok=True)
        except OSError as e:
            raise ValueError(
                f"Cannot create TextData folder at {text_data_dir}: {e}"
            )
        
        # Process each file individually
        results = []
        successful = 0
        failed = 0
        
        for file_path in files_to_process:
            try:
                filename = os.path.basename(file_path)
                ext = get_file_extension(file_path)
                if not ext:
                    msg = _batch_file_extension_missing_message(filename)
                    results.append({
                        'filename': filename,
                        'text': None,
                        'summary': None,
                        'text_file': None,
                        'summary_file': None,
                        'accuracy': None,
                        'status': 'failed',
                        'error': msg,
                    })
                    failed += 1
                    continue
                if ext not in BATCH_ALLOWED_EXTENSIONS:
                    msg = _batch_unsupported_type_message(ext, folder_validation_type)
                    results.append({
                        'filename': filename,
                        'text': None,
                        'summary': None,
                        'text_file': None,
                        'summary_file': None,
                        'accuracy': None,
                        'status': 'failed',
                        'error': msg,
                    })
                    failed += 1
                    continue
                try:
                    fsize = os.path.getsize(file_path)
                except OSError as e:
                    results.append({
                        'filename': filename,
                        'text': None,
                        'summary': None,
                        'text_file': None,
                        'summary_file': None,
                        'accuracy': None,
                        'status': 'failed',
                        'error': f"FILE_READ_ERROR: Cannot read file size: {e}",
                    })
                    failed += 1
                    continue
                if fsize <= 0:
                    msg = _batch_empty_file_message(filename, folder_validation_type)
                    results.append({
                        'filename': filename,
                        'text': None,
                        'summary': None,
                        'text_file': None,
                        'summary_file': None,
                        'accuracy': None,
                        'status': 'failed',
                        'error': msg,
                    })
                    failed += 1
                    continue
                if fsize > max_bytes:
                    fmb = fsize / (1024 * 1024)
                    msg = _batch_file_too_large_message(filename, fmb, folder_validation_type)
                    results.append({
                        'filename': filename,
                        'text': None,
                        'summary': None,
                        'text_file': None,
                        'summary_file': None,
                        'accuracy': None,
                        'status': 'failed',
                        'error': msg,
                    })
                    failed += 1
                    continue
                
                self.logger.info(f"Processing file: {filename}")
                
                # Extract text
                file_ext = ext
                try:
                    if file_ext == 'pdf':
                        text, total_time, extraction_time, method, accuracy = (
                            process_pdf_hybrid_enhanced(file_path)
                        )
                    elif file_ext == 'docx':
                        text, total_time, extraction_time, images_extracted, accuracy = (
                            process_docx_hybrid(file_path)
                        )
                        method = "DOCX Hybrid"
                    else:
                        text, total_time, extraction_time, accuracy = (
                            process_image_hybrid(file_path)
                        )
                        method = "AI OCR"
                    
                    # Ensure text is string
                    if text is None:
                        text = ""
                    else:
                        text = str(text)
                    
                    accuracy = float(accuracy) if accuracy else 0.0
                    word_count = len(re.findall(r'\w+', text)) if text else 0
                    char_count = len(text) if text else 0
                    
                    # Treat AI/OCR error responses as extraction failure; do not save .txt
                    if is_extraction_error(text):
                        error_reason = parse_extraction_error_reason(text)
                        error_reason = _normalize_pdf_password_error_message(
                            filename, error_reason
                        )
                        try:
                            log_extraction_details(
                                filename=filename,
                                method=method,
                                extraction_time=extraction_time,
                                total_time=extraction_time,
                                accuracy_score=accuracy,
                                char_count=0,
                                word_count=0,
                                document_type=None,
                                document_type_detection_time=0.0,
                                document_type_detection_confidence=None,
                                error_message=f"Extraction failed: {error_reason}",
                                summarization_time=0.0,
                                endpoint='/batch/process-folder'
                            )
                        except Exception as csv_error:
                            self.logger.warning(f"Failed to log extraction details to CSV for {filename}: {str(csv_error)}")
                        results.append({
                            'filename': filename,
                            'text': None,
                            'summary': None,
                            'text_file': None,
                            'summary_file': None,
                            'accuracy': None,
                            'status': 'failed',
                            'error': error_reason
                        })
                        failed += 1
                        continue
                    
                except Exception as e:
                    self.logger.error(
                        f"Error extracting text from {filename}: {str(e)}",
                        exc_info=True
                    )
                    err_display = _normalize_pdf_password_error_message(
                        filename, f"Text extraction failed: {str(e)}"
                    )
                    results.append({
                        'filename': filename,
                        'text': None,
                        'summary': None,
                        'text_file': None,
                        'summary_file': None,
                        'accuracy': None,
                        'status': 'failed',
                        'error': err_display
                    })
                    failed += 1
                    # Log to CSV
                    try:
                        log_extraction_details(
                            filename=filename,
                            method="Error",
                            extraction_time=0.0,
                            total_time=0.0,
                            accuracy_score=0.0,
                            char_count=0,
                            word_count=0,
                            document_type=None,
                            document_type_detection_time=0.0,
                            document_type_detection_confidence=None,
                            error_message=err_display,
                            summarization_time=0.0,
                            endpoint='/batch/process-folder'
                        )
                    except Exception as csv_error:
                        self.logger.warning(f"Failed to log extraction details to CSV for {filename}: {str(csv_error)}")
                    continue
                
                # Generate summary only when summary=True (parameter)
                summary_text = None
                summarization_time = 0.0
                if summary:
                    try:
                        if text and text.strip():
                            summary_start_time = datetime.now()
                            summary_text = summarize_text(text)
                            summarization_time = (datetime.now() - summary_start_time).total_seconds()
                            if summary_text:
                                summary_text = str(summary_text).strip()
                                if not summary_text:
                                    summary_text = None
                        else:
                            self.logger.warning(f"No text extracted from {filename}, skipping summary generation")
                    except Exception as e:
                        self.logger.warning(
                            f"Error generating summary for {filename}: {str(e)}",
                            exc_info=True
                        )
                        summary_text = None
                        summarization_time = 0.0
                
                # Save text file: {filename}_text.txt under TextData subfolder
                text_file_path = None
                try:
                    filename_without_ext = os.path.splitext(filename)[0]
                    text_file_path = os.path.join(text_data_dir, f"{filename_without_ext}_text.txt")
                    with open(text_file_path, 'w', encoding='utf-8') as f:
                        f.write(text)
                    self.logger.debug(f"Saved text file: {text_file_path}")
                except Exception as e:
                    self.logger.warning(
                        f"Error saving text file for {filename}: {str(e)}"
                    )
                    results.append({
                        'filename': filename,
                        'text': None,
                        'summary': None,
                        'text_file': None,
                        'summary_file': None,
                        'accuracy': None,
                        'status': 'failed',
                        'error': f"Failed to save text file: {str(e)}"
                    })
                    failed += 1
                    continue
                
                # Save summary file: {filename}_summary.txt under TextData subfolder (only when summary=True and summary was generated)
                summary_file_path = None
                if summary_text:
                    try:
                        filename_without_ext = os.path.splitext(filename)[0]
                        summary_file_path = os.path.join(text_data_dir, f"{filename_without_ext}_summary.txt")
                        with open(summary_file_path, 'w', encoding='utf-8') as f:
                            f.write(summary_text)
                        self.logger.debug(f"Saved summary file: {summary_file_path}")
                    except Exception as e:
                        self.logger.warning(
                            f"Error saving summary file for {filename}: {str(e)}"
                        )
                        summary_file_path = None
                
                # Log successful extraction to CSV
                try:
                    total_time = extraction_time + summarization_time
                    log_extraction_details(
                        filename=filename,
                        method=method,
                        extraction_time=extraction_time,
                        total_time=total_time,
                        accuracy_score=accuracy,
                        char_count=char_count,
                        word_count=word_count,
                        document_type=None,
                        document_type_detection_time=0.0,
                        document_type_detection_confidence=None,
                        error_message=None,
                        summarization_time=summarization_time,
                        endpoint='/batch/process-folder'
                    )
                except Exception as csv_error:
                    self.logger.warning(f"Failed to log extraction details to CSV for {filename}: {str(csv_error)}")
                
                # Add successful result
                results.append({
                    'filename': filename,
                    'text': text,
                    'summary': summary_text,
                    'text_file': text_file_path,
                    'summary_file': summary_file_path,
                    'accuracy': accuracy,
                    'status': 'success',
                    'error': None
                })
                successful += 1
                
            except Exception as e:
                self.logger.error(
                    f"Unexpected error processing file {file_path}: {str(e)}",
                    exc_info=True
                )
                filename = os.path.basename(file_path)
                err_outer = _normalize_pdf_password_error_message(
                    filename, f"Unexpected error: {str(e)}"
                )
                results.append({
                    'filename': filename,
                    'text': None,
                    'summary': None,
                    'text_file': None,
                    'summary_file': None,
                    'accuracy': None,
                    'status': 'failed',
                    'error': err_outer
                })
                failed += 1
        
        # Calculate processing time
        processing_time = (datetime.now() - start_time).total_seconds()
        
        self.logger.info(
            f"File-wise folder processing completed for {folder_path}: "
            f"total_files={len(files_to_process)}, "
            f"successful={successful}, "
            f"failed={failed}, "
            f"processing_time={processing_time:.2f}s"
        )
        
        return {
            'folder_path': folder_path,
            'total_files': len(files_to_process),
            'successful': successful,
            'failed': failed,
            'processing_time': processing_time,
            'files': results
        }
    
    def read_input_json(self, jobid_path: str) -> Dict[str, Any]:
        """Read and validate Input.json file.
        
        Args:
            jobid_path: Path to the JOBID folder.
        
        Returns:
            Dict[str, Any]: Parsed Input.json content.
        
        Raises:
            FileNotFoundError: If Input.json doesn't exist.
            ValueError: If Input.json is invalid or missing required fields.
        """
        input_json_path = os.path.join(jobid_path, 'Input.json')
        
        if not os.path.exists(input_json_path):
            self.logger.error(
                f"Input.json not found in JOBID folder: {input_json_path}"
            )
            raise FileNotFoundError(
                f"Input.json not found in JOBID folder: {input_json_path}"
            )
        
        try:
            with open(input_json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except json.JSONDecodeError as e:
            self.logger.error(
                f"Invalid JSON in Input.json at {input_json_path}: {str(e)}",
                exc_info=True
            )
            raise ValueError(
                f"Invalid JSON in Input.json: {str(e)}"
            )
        except Exception as e:
            self.logger.error(
                f"Error reading Input.json at {input_json_path}: {str(e)}",
                exc_info=True
            )
            raise ValueError(
                f"Error reading Input.json: {str(e)}"
            )
        
        # Validate required fields (accept either hasSubFolder or hasSubfolder)
        required_fields = ['scannedFileCount', 'outputFormat', 'output']
        for field in required_fields:
            if field not in data:
                error_msg = f"Input.json missing required field '{field}' at {input_json_path}"
                self.logger.error(error_msg)
                raise ValueError(
                    f"Input.json missing required field: {field}"
                )
        if 'hasSubFolder' not in data and 'hasSubfolder' not in data:
            error_msg = f"Input.json missing required field 'hasSubFolder' or 'hasSubfolder' at {input_json_path}"
            self.logger.error(error_msg)
            raise ValueError(
                "Input.json missing required field: hasSubFolder or hasSubfolder"
            )

        # Normalize alternate key names into the internal canonical keys used downstream.
        # Priority is given to the newer camelCase fields from Input.json.
        if 'hasSubFolder' in data:
            data['hasSubfolder'] = data.get('hasSubFolder')
        elif 'hasSubfolder' in data:
            data['hasSubFolder'] = data.get('hasSubfolder')

        if 'appendToDoc' in data:
            data['append'] = data.get('appendToDoc')
        elif 'append' in data:
            data['appendToDoc'] = data.get('append')

        if 'deleteImages' in data:
            data['delete_images'] = data.get('deleteImages')
        elif 'delete_images' in data:
            data['deleteImages'] = data.get('delete_images')

        return data
    
    def call_file_convert_api(
        self,
        jobid: str,
        domain: str,
        output_format: str,
        output: str
    ) -> Dict[str, Any]:
        """Call FileConvert API to convert files.
        
        Calls the external FileConvert API to convert files in the specified
        JOBID folder to the requested format.
        
        Args:
            jobid: The JOBID folder name.
            output_format: The output format (e.g., 'pdf', 'tiff', 'jpeg', 'jpg').
            output: The output type ('single' or other value).
        
        Returns:
            Dict[str, Any]: Dictionary containing:
                - 'success': bool - Whether the API call succeeded
                - 'response': Optional[Dict] - API response data if successful
                - 'error': Optional[str] - Error message if failed
        """
        # Determine single parameter value
        single_value = "true" if output.lower() == "single" else "false"
        
        # Construct API URL with Linux path format
        api_url = (
            f"http://3.151.229.56:5050/api/Test/FileConvert"
            # f"?rootFolder=/app/data/Workspaces/uploads/{jobid}"
            f"?rootFolder=/app/data/Workspaces/uploads/{domain}/{jobid}"
            f"&formatType={output_format}"
            f"&single={single_value}"
        )
        
        self.logger.info(
            f"Calling FileConvert API for JOBID {jobid}: "
            f"formatType={output_format}, single={single_value}"
        )
        
        try:
            # Make API call with timeout
            response = requests.get(api_url, timeout=30)
            
            # Check if request was successful
            if response.status_code == 200:
                try:
                    response_data = response.json()
                    self.logger.info(
                        f"FileConvert API call successful for JOBID {jobid}: "
                        f"{response_data.get('message', 'Conversion completed')}"
                    )
                    return {
                        'success': True,
                        'response': response_data,
                        'error': None
                    }
                except json.JSONDecodeError as e:
                    self.logger.warning(
                        f"FileConvert API returned invalid JSON for JOBID {jobid}: {str(e)}"
                    )
                    return {
                        'success': False,
                        'response': None,
                        'error': f"Invalid JSON response: {str(e)}"
                    }
            else:
                error_msg = (
                    f"FileConvert API returned status code {response.status_code} "
                    f"for JOBID {jobid}"
                )
                self.logger.warning(error_msg)
                return {
                    'success': False,
                    'response': None,
                    'error': error_msg
                }
        
        except requests.exceptions.Timeout:
            error_msg = f"FileConvert API call timed out for JOBID {jobid}"
            self.logger.warning(error_msg)
            return {
                'success': False,
                'response': None,
                'error': error_msg
            }
        
        except requests.exceptions.ConnectionError as e:
            error_msg = f"FileConvert API connection error for JOBID {jobid}: {str(e)}"
            self.logger.warning(error_msg)
            return {
                'success': False,
                'response': None,
                'error': error_msg
            }
        
        except requests.exceptions.RequestException as e:
            error_msg = f"FileConvert API request error for JOBID {jobid}: {str(e)}"
            self.logger.warning(error_msg)
            return {
                'success': False,
                'response': None,
                'error': error_msg
            }
        
        except Exception as e:
            error_msg = f"Unexpected error calling FileConvert API for JOBID {jobid}: {str(e)}"
            self.logger.warning(error_msg, exc_info=True)
            return {
                'success': False,
                'response': None,
                'error': error_msg
            }
    
    def find_files_to_process(
        self,
        folder_path: str,
        has_subfolder: bool
    ) -> List[str]:
        """Find all files to process in folder.
        
        Input.json is read only at the JOBID root (folder_path). When has_subfolder
        is true, direct child directories (DOCID folders) are scanned using the
        root Input.json's outputFormat; subfolders do not contain Input.json.
        
        Args:
            folder_path: Path to the JOBID folder to search (root).
            has_subfolder: If true, include files from direct child directories.
        
        Returns:
            List[str]: List of file paths to process.
        """
        files = []
        
        # Always process root folder first
        try:
            input_json = self.read_input_json(folder_path)
            output_format = input_json.get('outputFormat', '')
            root_files = self._find_files_in_folder(folder_path, output_format)
            files.extend(root_files)
        except Exception as e:
            self.logger.error(
                f"Error reading Input.json from {folder_path}: {str(e)}"
            )
            # Fallback: find all supported files in root
            output_format = ''
            root_files = self._find_files_in_folder(folder_path, '')
            files.extend(root_files)
        
        # If hasSubFolder is true, scan direct child directories (DOCID folders) only.
        # Subfolders do not contain Input.json; root Input.json describes the entire JOBID.
        if has_subfolder:
            for entry in os.listdir(folder_path):
                subdir_path = os.path.join(folder_path, entry)
                if os.path.isdir(subdir_path) and entry != 'TextData':
                    subdir_files = self._find_files_in_folder(
                        subdir_path, output_format
                    )
                    files.extend(subdir_files)
        
        return files
    
    def find_all_content_files_for_validation(
        self,
        folder_path: str,
        has_subfolder: bool,
    ) -> List[str]:
        """List every non-metadata file under the JOBID tree (no extension or size filter).
        
        Used to apply the same allowed-extensions and MAX_FILE_SIZE_MB rules as single-file APIs.
        """
        files: List[str] = []
        try:
            self.read_input_json(folder_path)
        except Exception as e:
            self.logger.error(
                f"Error reading Input.json from {folder_path}: {str(e)}"
            )
        output_format = ""
        root_files = self._find_files_in_folder(
            folder_path, output_format, require_supported=False
        )
        files.extend(root_files)
        if has_subfolder:
            for entry in os.listdir(folder_path):
                subdir_path = os.path.join(folder_path, entry)
                if os.path.isdir(subdir_path) and entry != "TextData":
                    subdir_files = self._find_files_in_folder(
                        subdir_path, output_format, require_supported=False
                    )
                    files.extend(subdir_files)
        return sorted(set(files))
    
    def _find_files_in_folder(
        self,
        folder_path: str,
        output_format: str,
        require_supported: bool = True,
    ) -> List[str]:
        """Find files in a specific folder.
        
        Args:
            folder_path: Path to the folder.
            output_format: Expected output format (e.g., 'jpg', 'pdf').
                          If empty, finds all supported files (or all files if require_supported is False).
            require_supported: If True, only include extensions supported for extraction (same as API).
        
        Returns:
            List[str]: List of file paths.
        """
        files = []
        
        if not os.path.exists(folder_path):
            return files
        
        for filename in os.listdir(folder_path):
            # Skip Input.json and .txt files
            if filename.lower() == 'input.json' or filename.lower().endswith('.txt'):
                continue
            
            file_path = os.path.join(folder_path, filename)
            
            # Skip directories
            if os.path.isdir(file_path):
                continue
            
            if require_supported and not is_supported_file(file_path):
                continue
            
            # Filter by output format if specified
            if output_format:
                file_ext = get_file_extension(file_path)
                # Normalize format (jpg/jpeg are equivalent)
                if output_format.lower() == 'jpg':
                    if file_ext not in ['jpg', 'jpeg']:
                        continue
                elif file_ext != output_format.lower():
                    continue
            
            files.append(file_path)
        
        return sorted(files)
    
    def process_file(
        self,
        file_path: str,
        extraction_type: str,
        process_type: str = None,
        is_batch: bool = False,
        text_data_output_dir: Optional[str] = None,
        auth_token: Optional[str] = None,
        embedded_images_save_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Process a single file.
        
        Performs extraction based on extraction_type, saves .txt file,
        and returns result metadata.
        
        Args:
            file_path: Path to the file to process.
            extraction_type: Type of extraction for endpoint logging (e.g., 'extract-text', 'extract-template', 'extract-summary').
            process_type: Optional override for actual processing type. If None, uses extraction_type.
                         Used in batch processing where text extraction happens per-file but endpoint should reflect batch type.
            is_batch: Whether this is batch processing. If True, endpoint will be prefixed with '/batch/'.
            text_data_output_dir: Optional directory for the extracted .txt (e.g. TextData or TextData/subfolder). If set, .txt is written there instead of next to the source file.
            embedded_images_save_dir: Optional directory for PDF/DOCX embedded images (batch + EMBEDDED_IMAGE_STORE).
        
        Returns:
            Dict[str, Any]: Processing result with extraction data and metadata.
        """
        # Use process_type for actual processing, extraction_type for endpoint logging
        actual_process_type = process_type if process_type is not None else extraction_type
        
        filename = os.path.basename(file_path)
        self.logger.info(
            f"Processing file: {filename} (extraction_type: {extraction_type}, process_type: {actual_process_type})"
        )
        
        file_ext = get_file_extension(file_path)
        
        # Perform text extraction first (required for all types)
        try:
            if file_ext == 'pdf':
                text, total_time, extraction_time, method, accuracy = (
                    process_pdf_hybrid_enhanced(
                        file_path,
                        embedded_images_save_dir=embedded_images_save_dir,
                    )
                )
            elif file_ext == 'docx':
                text, total_time, extraction_time, images_extracted, accuracy = (
                    process_docx_hybrid(
                        file_path,
                        embedded_images_save_dir=embedded_images_save_dir,
                    )
                )
                method = "DOCX Hybrid"
            else:
                text, total_time, extraction_time, accuracy = (
                    process_image_hybrid(file_path)
                )
                method = "AI OCR"
            
            # Ensure text is string
            if text is None:
                text = ""
            else:
                text = str(text)
            
            accuracy = float(accuracy) if accuracy else 0.0
            word_count = len(re.findall(r'\w+', text)) if text else 0
            char_count = len(text) if text else 0
            
            # Treat AI/OCR error responses as extraction failure; do not save .txt
            if is_extraction_error(text):
                error_reason = parse_extraction_error_reason(text)
                try:
                    endpoint_map = {
                        'extract-text': '/extract-text',
                        'extract-template': '/extract-template',
                        'extract-summary': '/extract-summary'
                    }
                    endpoint = endpoint_map.get(extraction_type, '/extract-text')
                    if is_batch:
                        endpoint = f'/batch{endpoint}'
                    log_extraction_details(
                        filename=filename,
                        method=method or "Error",
                        extraction_time=extraction_time,
                        total_time=total_time,
                        accuracy_score=accuracy,
                        char_count=0,
                        word_count=0,
                        document_type=None,
                        document_type_detection_time=0.0,
                        document_type_detection_confidence=None,
                        error_message=f"Extraction failed: {error_reason}",
                        summarization_time=0.0,
                        endpoint=endpoint
                    )
                except Exception as csv_error:
                    self.logger.warning(f"Failed to log extraction details to CSV for {filename}: {str(csv_error)}")
                return {
                    'filename': filename,
                    'filepath': file_path,
                    'status': 'failed',
                    'error': error_reason,
                    'extraction': {
                        'text': text,
                        'accuracy': accuracy,
                        'method': method,
                        'time_taken': extraction_time,
                        'total_time': total_time,
                        'char_count': char_count,
                        'word_count': word_count
                    },
                    'txt_file': None
                }

            report_from_context(
                ServiceName.EXTRACTION_SERVICE,
                BatchStatus.EXTRACTION_DONE,
                message=f"Extraction done for {filename}",
                metadata={
                    "filename": filename,
                    "method": method,
                    "accuracy": accuracy,
                },
            )
            
        except Exception as e:
            self.logger.error(
                f"Error extracting text from {filename} (filepath: {file_path}): {str(e)}",
                exc_info=True
            )
            
            # Log failed extraction to CSV
            try:
                # Map extraction_type to endpoint
                endpoint_map = {
                    'extract-text': '/extract-text',
                    'extract-template': '/extract-template',
                    'extract-summary': '/extract-summary'
                }
                endpoint = endpoint_map.get(extraction_type, '/extract-text')
                # Add /batch/ prefix if this is batch processing
                if is_batch:
                    endpoint = f'/batch{endpoint}'
                
                log_extraction_details(
                    filename=filename,
                    method="Error",
                    extraction_time=0.0,
                    total_time=0.0,
                    accuracy_score=0.0,
                    char_count=0,
                    word_count=0,
                    document_type=None,
                    document_type_detection_time=0.0,
                    document_type_detection_confidence=None,
                    error_message=f"Text extraction failed: {str(e)}",
                    summarization_time=0.0,
                    endpoint=endpoint
                )
            except Exception as csv_error:
                self.logger.warning(f"Failed to log extraction details to CSV for {filename}: {str(csv_error)}")
            
            return {
                'filename': filename,
                'filepath': file_path,
                'status': 'failed',
                'error': f"Text extraction failed: {str(e)}"
            }
        
        # Save .txt file (to text_data_output_dir when in batch TextData flow, else next to source)
        txt_file_path = None
        try:
            txt_file_path = self.save_text_file(
                file_path, text, output_dir=text_data_output_dir
            )
            if txt_file_path:
                report_from_context(
                    ServiceName.EXTRACTION_SERVICE,
                    BatchStatus.FILE_SAVED,
                    message=f"Text file saved for {filename}",
                    metadata={"filename": filename, "txtPath": txt_file_path},
                )
        except Exception as e:
            self.logger.warning(
                f"Error saving .txt file for {filename}: {str(e)}"
            )
        
        # Build base result
        result = {
            'filename': filename,
            'filepath': file_path,
            'extraction': {
                'text': text,
                'accuracy': accuracy,
                'method': method,
                'time_taken': extraction_time,
                'total_time': total_time,  # Store total_time for CSV logging
                'char_count': char_count,
                'word_count': word_count
            },
            'txt_file': txt_file_path,
            'status': 'success'
        }
        
        # Perform additional extraction based on type (use actual_process_type for processing logic)
        document_type_detection_time = 0.0
        mapping_time = 0.0
        
        if actual_process_type == 'extract-template':
            try:
                # Detect document type - track time
                detection_start_time = datetime.now()
                document_type, confidence = detect_document_type(text)
                document_type_detection_time = (datetime.now() - detection_start_time).total_seconds()
                
                # Get template keys if document type is known
                structured_data = None
                mapping_start_time = datetime.now()
                if document_type and document_type != 'others':
                    try:
                        # Get template key names (List[str]) for extraction
                        template_keys = (
                            get_template_key_names(document_type, auth_token)
                            if auth_token
                            else []
                        )
                        if template_keys:
                            structured_data = extract_structured_data(
                                text,
                                document_type,
                                template_keys
                            )
                    except Exception as e:
                        self.logger.warning(
                            f"Error extracting structured data for {filename}: {str(e)}"
                        )
                
                # If no structured data from template, use dynamic extraction
                if not structured_data or all(
                    v is None for v in structured_data.values()
                ):
                    structured_data = extract_dynamic_key_value_pairs(text)
                
                mapping_time = (datetime.now() - mapping_start_time).total_seconds()
                
                result['structured_data'] = structured_data
                result['document_type'] = document_type
                result['template_detection_confidence'] = confidence
                result['document_type_detection_time'] = document_type_detection_time
                result['mapping_time'] = mapping_time
            except Exception as e:
                self.logger.warning(
                    f"Error in template extraction for {filename}: {str(e)}"
                )
                result['structured_data'] = {}
                result['document_type'] = None
                result['template_detection_confidence'] = None
                result['document_type_detection_time'] = 0.0
                result['mapping_time'] = 0.0
        
        elif actual_process_type == 'extract-summary':
            summarization_time = 0.0
            try:
                summary_start_time = datetime.now()
                summary = summarize_text(text)
                summarization_time = (datetime.now() - summary_start_time).total_seconds()
                result['summary'] = summary if summary else None
                result['summarization_time'] = summarization_time
            except Exception as e:
                self.logger.warning(
                    f"Error generating summary for {filename}: {str(e)}"
                )
                result['summary'] = None
                result['summarization_time'] = 0.0
        
        # Log successful extraction to CSV
        try:
            # Get values from result (may be set during per-file processing)
            document_type = result.get('document_type')
            document_type_detection_time = result.get('document_type_detection_time', 0.0)
            document_type_detection_confidence = result.get('template_detection_confidence')
            summarization_time = result.get('summarization_time', 0.0)
            mapping_time = result.get('mapping_time', 0.0)
            
            # Calculate total time correctly
            # If we have per-file processing (detection, mapping, summarization), add those times
            # Otherwise, use the total_time from extraction function (includes extraction overhead)
            # Note: For batch extract-template and extract-summary, document_type detection
            # happens at batch level on combined text, so per-file values will be None/0.0
            # For per-file extract-template (when extraction_type == 'extract-template'),
            # document_type and times are tracked above
            if document_type_detection_time > 0.0 or mapping_time > 0.0 or summarization_time > 0.0:
                # Per-file processing occurred, calculate total from components
                total_time = extraction_time + document_type_detection_time + mapping_time + summarization_time
            else:
                # No per-file processing, use total_time from extraction function
                # (includes any extraction overhead)
                total_time = result['extraction'].get('total_time', extraction_time)
            
            # Map extraction_type to endpoint
            endpoint_map = {
                'extract-text': '/extract-text',
                'extract-template': '/extract-template',
                'extract-summary': '/extract-summary'
            }
            endpoint = endpoint_map.get(extraction_type, '/extract-text')
            # Add /batch/ prefix if this is batch processing
            if is_batch:
                endpoint = f'/batch{endpoint}'
            
            log_extraction_details(
                filename=filename,
                method=method,
                extraction_time=extraction_time,
                total_time=total_time,
                accuracy_score=accuracy,
                char_count=char_count,
                word_count=word_count,
                document_type=document_type,
                document_type_detection_time=document_type_detection_time,
                document_type_detection_confidence=document_type_detection_confidence,
                error_message=None,
                summarization_time=summarization_time,
                endpoint=endpoint
            )
        except Exception as csv_error:
            self.logger.warning(f"Failed to log extraction details to CSV for {filename}: {str(csv_error)}")
        
        return result
    
    def _get_text_data_output_dir(
        self,
        jobid_path: str,
        file_path: str,
        has_subfolder: bool
    ) -> str:
        """Return the TextData output directory for a file (batch JOBID flow).
        
        No subfolders: all .txt go under {jobid}/TextData/.
        With subfolders: .txt go under {jobid}/TextData/{subfolder_name}/.
        """
        text_data_root = os.path.join(jobid_path, "TextData")
        if not has_subfolder:
            return text_data_root
        rel = os.path.relpath(os.path.dirname(file_path), jobid_path)
        if rel == ".":
            return text_data_root
        return os.path.join(text_data_root, rel)
    
    def save_text_file(
        self,
        source_path: str,
        extracted_text: str,
        output_dir: Optional[str] = None
    ) -> str:
        """Save extracted text as .txt file.
        
        Creates a .txt file with the same name as the source file.
        If output_dir is provided (batch TextData flow), saves there; otherwise
        saves in the same directory as the source file.
        
        Args:
            source_path: Path to the source file.
            extracted_text: Extracted text to save.
            output_dir: Optional directory for the .txt file (e.g. TextData or TextData/subfolder).
        
        Returns:
            str: Path to the saved .txt file.
        
        Raises:
            IOError: If file writing fails.
        """
        filename_without_ext = os.path.splitext(
            os.path.basename(source_path)
        )[0]
        if output_dir is not None:
            ensure_directory_exists(output_dir)
            dir_path = output_dir
        else:
            dir_path = os.path.dirname(source_path)
        
        txt_file_path = os.path.join(dir_path, f"{filename_without_ext}.txt")
        
        try:
            with open(txt_file_path, 'w', encoding='utf-8') as f:
                f.write(extracted_text)
            self.logger.debug(f"Saved .txt file: {txt_file_path}")
        except Exception as e:
            raise IOError(f"Error writing .txt file: {str(e)}")
        
        return txt_file_path
    
    def create_jobid_json(
        self,
        jobid: str,
        extraction_type: str,
        results: List[Dict[str, Any]],
        start_time: datetime,
        processing_time: float,
        domain: str,
        structured_data: Optional[Dict[str, Any]] = None,
        document_type: Optional[str] = None,
        template_detection_confidence: Optional[float] = None,
        validation_passed: Optional[bool] = None,
        missing_required_keys: Optional[List[str]] = None,
        validation_details: Optional[Dict[str, Any]] = None,
        summary: Optional[str] = None,
        text_data_root: Optional[str] = None,
        append: Optional[bool] = None,
        delete_images: Optional[bool] = None,
        document_indices: Optional[List[Dict[str, Any]]] = None,
        doc_type_id_raw: Optional[str] = None,
        doc_type_display_name: Optional[str] = None,
        indices_count: Optional[str] = None,
        documents_list: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """Create consolidated {jobid}.json output file.
        
        Aggregates all file processing results into a single JSON file
        saved in app/data/Workspaces/inputJsonFiles/<domain>/{jobid}.json.
        The filename is {jobid}.json where jobid is the folder name (e.g., "jobid.json", "bisjobid.json").
        
        The JSON file contains the same structure as the API response:
        - "success": Always true
        - "jobid": "{jobid}" - The actual folder name/JOBID
        - "extraction_type": Type of extraction performed
        - "total_files", "successful", "failed": Statistics
        - "processing_time": Processing time in seconds
        - "output_file": Path to this JSON file
        - "raw_text": Combined extracted text from all files
        - "raw_text_file": Path to raw_text.txt file
        - "files": Array of file processing results
        - "message": Success message
        - "timestamp": ISO timestamp when processing completed
        - For extract-template: "structured_data", "document_type", "template_detection_confidence"
        
        Args:
            jobid: The folder name which is the JOBID (e.g., "jobid", "bisjobid").
                  Used for both filename ({jobid}.json) and "jobid" field in JSON.
            extraction_type: Type of extraction performed.
            domain: Domain folder name used to isolate outputs (e.g., "1-2").
            results: List of file processing results.
            start_time: Start time of processing.
            processing_time: Total processing time in seconds.
            structured_data: Optional structured data extracted from combined text (for extract-template).
            document_type: Optional detected document type (for extract-template).
            template_detection_confidence: Optional confidence score (for extract-template).
        
        Returns:
            Dict[str, Any]: Dictionary containing output_file path, raw_text, and raw_text_file path.
        
        Raises:
            IOError: If file writing fails.
        """
        # Output dir for JSON: app/data/Workspaces/inputJsonFiles/<domain>
        jobid_output_dir = os.path.join(INPUT_JSON_FILES_FOLDER, domain)
        failure_cases_dir = os.path.join(FAILURE_CASES_FOLDER, domain)
        ensure_directory_exists(jobid_output_dir)
        ensure_directory_exists(failure_cases_dir)
        
        # Combine all extracted text from successful files
        raw_text_parts = []
        for result in results:
            if result.get('status') == 'success' and result.get('extraction'):
                extracted_text = result['extraction'].get('text', '')
                if extracted_text:
                    # Add filename as separator for clarity
                    filename = result.get('filename', '')
                    if filename:
                        raw_text_parts.append(f"=== {filename} ===\n{extracted_text}\n")
                    else:
                        raw_text_parts.append(extracted_text)
        
        # Combine all text
        combined_raw_text = "\n".join(raw_text_parts)
        
        # Create raw_text.txt: in TextData when text_data_root provided, else inputJsonFiles/<domain>.
        # Skip for extract-template (no raw_text file required).
        raw_text_dir = text_data_root if text_data_root is not None else jobid_output_dir
        raw_text_file_path = None
        if combined_raw_text and extraction_type != 'extract-template':
            raw_text_file_path = os.path.join(
                raw_text_dir,
                f"{jobid}_raw_text.txt"
            )
            try:
                if text_data_root is not None:
                    ensure_directory_exists(text_data_root)
                with open(raw_text_file_path, 'w', encoding='utf-8') as f:
                    f.write(combined_raw_text)
                self.logger.info(f"Created {jobid}_raw_text.txt: {raw_text_file_path}")
            except Exception as e:
                self.logger.warning(f"Error writing {jobid}_raw_text.txt: {str(e)}")
                raw_text_file_path = None
        
        # Calculate statistics
        successful_count = sum(1 for r in results if r.get('status') == 'success')
        failed_count = sum(1 for r in results if r.get('status') == 'failed')
        current_timestamp = datetime.now().isoformat()
        
        # Determine output folder based on validation status (for extract-template)
        # No sub-folders (single docid) + validation failed: write ONLY to failureCases/<domain>/jobid.json, not inputJsonFiles/<domain>.
        # With sub-folders (multi docid) + validation failed: write main to inputJsonFiles/<domain>; failed docids to failureCases/<domain>/jobid/docid/.
        # Without documents_list (legacy single-doc): on failure write to failureCases/<domain>/jobid.json.
        output_folder = jobid_output_dir
        validation_failed = False
        if extraction_type == 'extract-template':
            if documents_list:
                validation_failed = any(d.get('validation_passed') is False for d in documents_list)
                if validation_failed:
                    if len(documents_list) == 1:
                        output_folder = failure_cases_dir
                        ensure_directory_exists(failure_cases_dir)
                        self.logger.info(
                            f"Validation failed for JOBID {jobid} (no sub-folders). Saving only to failureCases folder."
                        )
                    else:
                        self.logger.info(
                            f"Validation failed for one or more docids in JOBID {jobid}. "
                            f"Main output to inputJsonFiles/<domain>; failed docids to failureCases/{domain}/{jobid}/<docid>/."
                        )
            else:
                validation_failed = validation_passed is False
                if validation_failed:
                    output_folder = failure_cases_dir
                    ensure_directory_exists(failure_cases_dir)
                    self.logger.info(
                        f"Validation failed for JOBID {jobid}. Saving to failureCases folder."
                    )
        
        # Create output file path: {jobid}.json (in inputJsonFiles/<domain> or failureCases for single-doc)
        output_file_path = os.path.join(
            output_folder,
            f"{jobid}.json"
        )
        
        # Build message based on extraction type, failures, and validation status
        if len(results) == 0:
            if extraction_type == 'extract-template' and documents_list:
                message = documents_list[0].get(
                    'message', 'No files were processed for this JOBID.'
                )
            else:
                message = 'No files were processed for this JOBID.'
        elif failed_count > 0:
            first_failed = next((r for r in results if r.get('status') == 'failed'), None)
            reason = first_failed.get('error', 'Unknown error') if first_failed else 'Unknown error'
            message = f"Extraction failed for {failed_count} of {len(results)} files: {reason}"
        elif extraction_type == 'extract-template' and validation_passed is not None:
            if validation_passed:
                message = f"Successfully processed {successful_count} of {len(results)} files. All required keys are mapped."
            else:
                missing_keys = missing_required_keys if missing_required_keys else []
                message = (
                    f"Successfully processed {successful_count} of {len(results)} files. "
                    f"Required Key is missing. "
                    f"{len(missing_keys)} required key(s) are missing: "
                    f"{', '.join(missing_keys) if missing_keys else 'N/A'}"
                )
        else:
            message = f"Successfully processed {successful_count} of {len(results)} files"
        
        # Create output data structure matching API response exactly
        # For extract-template, use DocumentsFile.documents[] structure
        if extraction_type == 'extract-template':
            if documents_list is not None:
                output_data = {'DocumentsFile': {'documents': documents_list}}
            else:
                jobid_folder_path = os.path.join(UPLOADS_FOLDER, domain, jobid)
                doc_indices = document_indices if document_indices is not None else []
                try:
                    doc_type_id_int = int(doc_type_id_raw) if doc_type_id_raw else None
                except (TypeError, ValueError):
                    doc_type_id_int = None
                doc_name = doc_type_display_name or document_type or "Others"
                doc_indices_count = indices_count if indices_count is not None else str(len(doc_indices))
                document_obj = {
                    'success': successful_count > 0,
                    'jobid': jobid,
                    'name': doc_name,
                    'path': os.path.join(jobid_folder_path, '*.*'),
                    'IndicesCount': doc_indices_count,
                    'docTypeId': doc_type_id_int,
                    'document_type': document_type,
                    'documentIndices': doc_indices,
                    'append': append,
                    'delete_images': delete_images,
                    'validation_passed': validation_passed,
                    'message': message,
                    'timestamp': current_timestamp
                }
                output_data = {'DocumentsFile': {'documents': [document_obj]}}
        else:
            # For other extraction types, use full structure
            output_data = {
                'success': successful_count > 0,
                'jobid': jobid,  # The folder name is the jobid
                'extraction_type': extraction_type,
                'total_files': len(results),
                'successful': successful_count,
                'failed': failed_count,
                'processing_time': processing_time,
                'output_file': output_file_path,  # Path to this JSON file
                'raw_text': combined_raw_text,  # Combined extracted text from all files
                'raw_text_file': raw_text_file_path,  # Path to raw_text.txt file
                'files': results,
                'message': message,  # Message with validation status if applicable
                'timestamp': current_timestamp  # ISO timestamp matching API response
            }
            
            # Add summary at top level (for extract-summary)
            if extraction_type == 'extract-summary':
                output_data['summary'] = summary
        
        # Write JSON file
        try:
            with open(output_file_path, 'w', encoding='utf-8') as f:
                json.dump(output_data, f, indent=2, ensure_ascii=False)
            self.logger.info(f"Created {jobid}.json: {output_file_path}")
        except Exception as e:
            self.logger.error(
                f"Error writing {jobid}.json to {output_file_path}: {str(e)}",
                exc_info=True
            )
            raise IOError(f"Error writing {jobid}.json: {str(e)}")
        
        # For extract-template with documents_list and sub-folders: write each failed docid to failureCases.
        # When len(documents_list)==1 (no sub-folders) the main file was already written to failureCases above; skip per-docid writes.
        # No sub-folders (docid == jobid): failureCases/<domain>/{jobid}.json. With sub-folders: failureCases/<domain>/{jobid}/{docid}/{docid}.json
        if extraction_type == 'extract-template' and documents_list and validation_failed and len(documents_list) > 1:
            for d in documents_list:
                if d.get('validation_passed') is not False:
                    continue
                path_raw = (d.get('path') or '').replace('*.*', '').rstrip(os.sep).rstrip('/')
                docid = os.path.basename(path_raw) if path_raw else jobid
                if docid == jobid:
                    docid_file_path = os.path.join(failure_cases_dir, f"{jobid}.json")
                else:
                    failure_cases_docid_dir = os.path.join(failure_cases_dir, jobid, docid)
                    ensure_directory_exists(failure_cases_docid_dir)
                    docid_file_path = os.path.join(failure_cases_docid_dir, f"{docid}.json")
                docid_output_data = {'DocumentsFile': {'documents': [d]}}
                try:
                    with open(docid_file_path, 'w', encoding='utf-8') as f:
                        json.dump(docid_output_data, f, indent=2, ensure_ascii=False)
                    self.logger.info(f"Created failed docid JSON: {docid_file_path}")
                except Exception as e:
                    self.logger.error(
                        f"Error writing failed docid {docid}.json to {docid_file_path}: {str(e)}",
                        exc_info=True
                    )
                    raise IOError(f"Error writing {docid}.json to {docid_file_path}: {str(e)}")
        
        # Return both file paths and raw_text; for extract-template also return append/delete_images
        out = {
            'output_file': output_file_path,
            'raw_text': combined_raw_text,
            'raw_text_file': raw_text_file_path,
            'message': message
        }
        if extraction_type == 'extract-template':
            out['append'] = append
            out['delete_images'] = delete_images
        return out


# ============================================================================
# Global singleton instance for backward compatibility
# ============================================================================

_batch_processor = BatchProcessor()


# ============================================================================
# Function-based API for backward compatibility
# ============================================================================

def process_jobid(
    jobid: str,
    extraction_type: str,
    domain: str,
    auth_token: Optional[str] = None,
) -> Dict[str, Any]:
    """Process all files in a JOBID folder.
    
    Backward compatibility function that delegates to BatchProcessor.
    
    Args:
        jobid: The JOBID folder name to process.
        extraction_type: Type of extraction to perform.
        domain: Domain folder name used to isolate uploads/output (e.g., "1-2").
        auth_token: Optional JWT token for template API. Required for extract-template.
    
    Returns:
        Dict[str, Any]: Processing results.
    """
    return _batch_processor.process_jobid(jobid, extraction_type, domain, auth_token)

