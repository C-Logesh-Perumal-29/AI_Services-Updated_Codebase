"""Pydantic models for API request/response schemas.

This module defines all Pydantic models used for request validation
and response serialization in the FastAPI endpoints.
"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class ExtractionResponse(BaseModel):
    """Response model for text extraction endpoints.
    
    Contains the extracted text, metadata about the extraction process,
    and optional structured data if template-based extraction was used.
    
    Attributes:
        success: Whether the extraction completed successfully. When False, the HTTP
            status is still 200 for /extract-text, /extract-template, and /extract-summary;
            use message for the reason.
        text: The extracted text content from the document.
        accuracy: Accuracy score (0.0-100.0) for the extraction.
        method: Extraction method used (e.g., "Native", "AI OCR", "Hybrid").
        time_taken: Time taken for extraction in seconds.
        char_count: Total number of characters in extracted text.
        word_count: Total number of words in extracted text.
        filename: Original filename of the uploaded document.
        timestamp: ISO format timestamp of when extraction completed.
        message: Optional success or error message.
        document_type: Detected or specified document type (e.g., "invoice").
        structured_data: Optional dictionary of extracted key-value pairs.
        template_detection_confidence: Confidence score (0.0-100.0) for document type detection.
        summary: Optional summary of the extracted text (if summarization was requested).
        extractiontimetaken: Seconds spent in OCR/text extraction (/extract-text, /extract-summary when set).
        summarytimetaken: Seconds spent generating summary (/extract-summary only when set).
        totaltimetaken: End-to-end wall time for the request (/extract-text, /extract-summary when set).
        validation_passed: Whether all required keys from template are mapped (only for template extraction).
        missing_required_keys: List of required keys that are missing from structured_data.
        validation_details: Detailed validation information including mapped/missing keys.
    """
    
    model_config = ConfigDict(exclude_none=True, exclude_unset=True)
    
    success: bool
    filename: str
    text: str
    accuracy: float
    timestamp: str
    message: Optional[str] = None
    document_type: Optional[str] = None
    structured_data: Optional[Dict[str, Any]] = None
    template_detection_confidence: Optional[float] = None
    summary: Optional[str] = None
    validation_passed: Optional[bool] = None
    missing_required_keys: Optional[List[str]] = None
    validation_details: Optional[Dict[str, Any]] = None
    method: Optional[str] = None
    time_taken: Optional[float] = None
    char_count: Optional[int] = None
    word_count: Optional[int] = None
    extractiontimetaken: Optional[float] = Field(
        default=None,
        description="Seconds for OCR/text extraction (single-file /extract-text and /extract-summary).",
    )
    summarytimetaken: Optional[float] = Field(
        default=None,
        description="Seconds for summarization (single-file /extract-summary only).",
    )
    totaltimetaken: Optional[float] = Field(
        default=None,
        description="Total wall-clock seconds for the single-file request.",
    )


class HealthResponse(BaseModel):
    """Response model for health check endpoint.
    
    Provides system status and configuration information.
    
    Attributes:
        status: Health status (typically "healthy").
        model: AI model name in use.
        endpoint: Base URL of the AI API endpoint.
        timestamp: ISO format timestamp of the health check.
    """
    
    status: str
    model: str
    endpoint: str
    timestamp: str


class TemplateCreateRequest(BaseModel):
    """Request model for creating a new document template.
    
    Attributes:
        document_type: Document type name (e.g., 'invoice', 'receipt').
            Will be normalized to lowercase with underscores.
        description: Human-readable description of the document type.
        keys: List of field names to extract from this document type.
            Must contain at least one key.
    """
    
    document_type: str = Field(
        ...,
        description="Document type name (e.g., 'invoice', 'receipt')"
    )
    description: str = Field(
        ...,
        description="Description of the document type"
    )
    keys: List[str] = Field(
        ...,
        min_items=1,
        description="List of field names to extract"
    )


class TemplateUpdateRequest(BaseModel):
    """Request model for updating an existing document template.
    
    All fields are optional. Only provided fields will be updated.
    
    Attributes:
        description: Updated description of the document type.
        keys: Updated list of field names to extract.
            If provided, replaces all existing keys.
    """
    
    description: Optional[str] = Field(
        None,
        description="Updated description of the document type"
    )
    keys: Optional[List[str]] = Field(
        None,
        min_items=1,
        description="Updated list of field names to extract"
    )


class TemplateResponse(BaseModel):
    """Response model for template operations (create, update, delete).
    
    Attributes:
        success: Whether the operation completed successfully.
        message: Success or error message.
        document_type: The document type name (normalized).
        description: Template description (None for delete operations).
        keys: List of template keys (None for delete operations).
        timestamp: ISO format timestamp of the operation.
    """
    
    success: bool
    message: str
    document_type: Optional[str] = None
    description: Optional[str] = None
    keys: Optional[List[str]] = None
    timestamp: str


class TemplateListResponse(BaseModel):
    """Response model for listing all available templates.
    
    Attributes:
        success: Whether the operation completed successfully.
        templates: Dictionary mapping document types to their template data.
        total_count: Total number of templates available.
        timestamp: ISO format timestamp of the request.
        message: Error or informational message when success is False.
    """
    
    success: bool
    templates: Dict[str, Dict[str, Any]]
    total_count: int
    timestamp: str
    message: Optional[str] = None


class TemplateKeyInfo(BaseModel):
    """Information about a template key.
    
    Attributes:
        id: The key ID from the external API.
        name: The normalized key name.
        required: Whether this key is required (True) or optional (False).
    """
    
    id: str
    name: str
    required: bool


class TemplateDetailResponse(BaseModel):
    """Response model for getting a specific template.
    
    Attributes:
        success: Whether the operation completed successfully.
        document_type: The document type name.
        document_type_id: The document type ID from the external API.
        description: Template description.
        keys: List of key information with id, name, and required fields.
        timestamp: ISO format timestamp of the request.
        message: Error or informational message when success is False.
    """
    
    success: bool
    document_type: str
    document_type_id: Optional[str] = None
    description: str
    keys: List[TemplateKeyInfo]
    timestamp: str
    message: Optional[str] = None


class FileExtractionData(BaseModel):
    """Extraction data for a single file.
    
    Attributes:
        text: Extracted text content.
        accuracy: Accuracy score (0.0-100.0).
        method: Extraction method used.
        time_taken: Time taken for extraction in seconds.
        char_count: Total number of characters.
        word_count: Total number of words.
    """
    
    model_config = ConfigDict(exclude_none=True, exclude_unset=True)
    
    text: str
    accuracy: float
    method: Optional[str] = None
    time_taken: Optional[float] = None
    char_count: Optional[int] = None
    word_count: Optional[int] = None


class FileProcessingResult(BaseModel):
    """Individual file processing result.
    
    Attributes:
        filename: Name of the processed file.
        filepath: Full path to the processed file.
        extraction: Extraction data for the file.
        txt_file: Path to the saved .txt file (if successful).
        structured_data: Extracted structured data (for template extraction).
        document_type: Detected document type (for template extraction).
        template_detection_confidence: Confidence score for document type detection.
        summary: Generated summary (for summary extraction).
        status: Processing status ('success' or 'failed').
        error: Error message if status is 'failed'.
    """
    
    model_config = ConfigDict(exclude_none=True, exclude_unset=True)
    
    filename: str
    text: Optional[str] = None
    accuracy: Optional[float] = None
    txt_file: Optional[str] = None
    extraction: Optional[FileExtractionData] = None
    filepath: Optional[str] = None
    structured_data: Optional[Dict[str, Any]] = None
    document_type: Optional[str] = None
    template_detection_confidence: Optional[float] = None
    summary: Optional[str] = None
    status: Optional[str] = None
    error: Optional[str] = None


class BatchProcessingResponse(BaseModel):
    """Response model for batch processing endpoints.
    
    Attributes:
        success: Whether the batch processing completed successfully.
        jobid: The JOBID that was processed.
        extraction_type: Type of extraction performed.
        total_files: Total number of files processed.
        successful: Number of successfully processed files.
        failed: Number of failed files.
        processing_time: Total processing time in seconds.
        output_file: Path to the created JOBID.json file.
        raw_text: Combined extracted text from all files.
        raw_text_file: Path to the created {jobid}_raw_text.txt file.
        structured_data: Extracted structured data (for extract-template, from combined text).
        document_type: Detected document type (for extract-template).
        template_detection_confidence: Confidence score for document type detection (for extract-template).
        validation_passed: Whether all required keys from template are mapped (for extract-template).
        missing_required_keys: List of required keys that are missing (for extract-template).
        validation_details: Detailed validation information (for extract-template).
        summary: Generated summary (for extract-summary, from combined text).
        files: List of individual file processing results.
        message: Optional success or error message.
        timestamp: ISO format timestamp of when processing completed.
    """
    
    model_config = ConfigDict(exclude_none=True, exclude_unset=True)
    
    success: bool
    jobid: str
    summary: Optional[str] = None
    output_file: str
    raw_text: Optional[str] = None
    raw_text_file: Optional[str] = None
    files: List[FileProcessingResult]
    message: Optional[str] = None
    timestamp: str
    extraction_type: Optional[str] = None
    total_files: Optional[int] = None
    successful: Optional[int] = None
    failed: Optional[int] = None
    processing_time: Optional[float] = None
    structured_data: Optional[Dict[str, Any]] = None
    document_type: Optional[str] = None
    template_detection_confidence: Optional[float] = None
    validation_passed: Optional[bool] = None
    missing_required_keys: Optional[List[str]] = None
    validation_details: Optional[Dict[str, Any]] = None


class DocumentIndexItem(BaseModel):
    """Single index entry for batch extract-template documentIndices.
    
    Attributes:
        name: Normalized key name (e.g. 'invoice_number').
        indexId: Index ID from doc-metadata getDocTypeIndices API.
        value: Extracted value as string.
    """
    name: str
    indexId: int
    value: str


class BatchExtractTemplateDocument(BaseModel):
    """Single document in DocumentsFile.documents for batch extract-template.
    
    Attributes:
        success: Whether processing completed successfully.
        jobid: The JOBID that was processed.
        name: Display name of document type (e.g. 'Invoice').
        path: Path to the JOBID folder with wildcard *.*.
        IndicesCount: Number of documentIndices (as string).
        docTypeId: Document type ID from getDocTypes API.
        document_type: Normalized document type (e.g. 'invoice').
        documentIndices: List of name, indexId, value per key.
        append: From Input.json.
        delete_images: From Input.json.
        validation_passed: Whether all required keys are mapped.
        message: Success or error message.
        timestamp: ISO format timestamp.
    """
    success: bool
    jobid: str
    name: str
    path: str
    IndicesCount: str
    docTypeId: Optional[int] = None
    document_type: Optional[str] = None
    documentIndices: List[DocumentIndexItem] = Field(default_factory=list)
    append: Optional[bool] = None
    delete_images: Optional[bool] = None
    validation_passed: Optional[bool] = None
    message: Optional[str] = None
    timestamp: str


class DocumentsFile(BaseModel):
    """Wrapper for batch extract-template response: documents array."""
    documents: List[BatchExtractTemplateDocument] = Field(default_factory=list)


class BatchExtractTemplateResponse(BaseModel):
    """Response model for batch extract-template endpoint.
    
    Top-level shape: DocumentsFile.documents[] with one document per job.
    
    Attributes:
        DocumentsFile: Wrapper containing the documents array.
    """
    DocumentsFile: DocumentsFile


class InputJsonSchema(BaseModel):
    """Schema for Input.json validation.
    
    Attributes:
        scannedFileCount: Total number of files to process.
        outputFormat: Target format for the post-processing FileConvert API (e.g., 'jpg', 'pdf'); not used to filter which files are extracted in batch.
        hasSubFolder: Whether to recursively process subfolders.
        output: Output type (e.g., 'single').
    """
    
    scannedFileCount: int
    outputFormat: str
    hasSubFolder: bool
    output: Optional[str] = None


class FolderProcessRequest(BaseModel):
    """Request model for file-wise folder processing endpoint.
    
    Attributes:
        folder_path: Path to the folder containing files to process.
        summary: If true, generate summary and create filename_summary.txt; if false, only extract text and create filename_text.txt.
    """
    
    folder_path: str = Field(
        ...,
        min_length=1,
        description="Path to the folder containing files to process"
    )
    summary: bool = Field(
        True,
        description="If true, generate summary and create filename_summary.txt; if false, only extract text and create filename_text.txt"
    )


class FileWiseSummaryResult(BaseModel):
    """Individual file result for file-wise batch processing.
    
    Attributes:
        filename: Name of the processed file.
        text_file: Path to the saved text file ({filename}_text.txt).
        summary_file: Path to the saved summary file ({filename}_summary.txt), when summary was requested.
        status: Processing status ('success' or 'failed').
        error: Error message if status is 'failed'.
    """
    
    model_config = ConfigDict(exclude_none=True, exclude_unset=True)
    
    filename: str
    text_file: Optional[str] = None
    summary_file: Optional[str] = None
    status: str
    error: Optional[str] = None


class FolderProcessResponse(BaseModel):
    """Response model for file-wise folder processing endpoint.
    
    Attributes:
        success: Whether the batch processing completed successfully.
        folder_path: The folder path that was processed.
        total_files: Total number of files processed.
        successful: Number of successfully processed files.
        failed: Number of failed files.
        processing_time: Total processing time in seconds.
        files: List of individual file processing results.
        message: Optional success or error message.
        timestamp: ISO format timestamp of when processing completed.
    """
    
    model_config = ConfigDict(exclude_none=True, exclude_unset=True)
    
    success: bool
    folder_path: str
    total_files: int
    successful: int
    failed: int
    processing_time: float
    files: List[FileWiseSummaryResult]
    message: Optional[str] = None
    timestamp: str

