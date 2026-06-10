"""Status and service name constants for AIP status API reporting."""

from enum import Enum


class ServiceName(str, Enum):
    """Module identifiers sent as serviceName in status payloads."""

    BATCH_PROCESSOR = "BatchProcessor"
    TEMPLATE_SERVICE = "TemplateService"
    EXTRACTION_SERVICE = "ExtractionService"
    CLASSIFICATION_SERVICE = "ClassificationService"
    MAPPING_SERVICE = "MappingService"
    VALIDATION_SERVICE = "ValidationService"
    OUTPUT_SERVICE = "OutputService"


class BatchStatus(str, Enum):
    """Status values sent to the AIP status API during extract-template batch."""

    BATCH_STARTED = "BATCH_STARTED"
    TEMPLATES_LOADED = "TEMPLATES_LOADED"
    INPUT_LOADED = "INPUT_LOADED"
    EXTRACTION_DONE = "EXTRACTION_DONE"
    FILE_SAVED = "FILE_SAVED"
    DOCTYPE_CLASSIFIED = "DOCTYPE_CLASSIFIED"
    KEYS_LOADED = "KEYS_LOADED"
    KEYS_MAPPED = "KEYS_MAPPED"
    VALIDATED = "VALIDATED"
    VALIDATION_FAILED = "VALIDATION_FAILED"
    JSON_SAVED = "JSON_SAVED"
    FILE_CONVERT_STARTED = "FILE_CONVERT_STARTED"
    FILE_CONVERT_DONE = "FILE_CONVERT_DONE"
    FILE_CONVERT_FAILED = "FILE_CONVERT_FAILED"
    FILE_CONVERT_SKIPPED = "FILE_CONVERT_SKIPPED"
    BATCH_COMPLETED = "BATCH_COMPLETED"
    BATCH_FAILED = "BATCH_FAILED"
