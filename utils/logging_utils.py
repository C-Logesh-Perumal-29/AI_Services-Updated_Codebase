"""Logging and CSV utilities.

This module provides logging configuration and CSV export functionality
for tracking extraction history and application events.
"""

import csv
import datetime
import logging
import os
from typing import Any, Dict

from utils.file_utils import FileUtils


class LoggingManager:
    """Manager class for logging configuration and CSV export.
    
    Provides methods for setting up logging and saving extraction
    history to CSV files.
    """
    
    CSV_FILE: str = 'extraction_history.csv'
    """Path to the extraction history CSV file."""
    
    @staticmethod
    def _get_log_file() -> str:
        """Get log file path from config or default.
        
        Returns:
            str: Path to the log file.
        """
        try:
            from config import LOG_FILE
            return LOG_FILE
        except ImportError:
            return 'extraction_log.log'
    
    @staticmethod
    def setup_logging() -> None:
        """Configure logging system for the application.
        
        Sets up logging with both file and console handlers. Uses force=True
        for Python 3.8+ to allow reconfiguration if logging was already set up.
        Falls back to standard configuration for older Python versions.
        
        Logs are written to the configured log file in append mode and also
        displayed on the console. Log level is configurable via LOG_LEVEL
        environment variable.
        
        Note:
            This should be called before any other operations that may log.
        """
        try:
            from config import LOG_LEVEL, LOG_FILE
        except ImportError:
            LOG_LEVEL = "INFO"
            LOG_FILE = 'extraction_log.log'
        
        # Convert string log level to logging constant
        numeric_level = getattr(logging, LOG_LEVEL.upper(), logging.INFO)
        if not isinstance(numeric_level, int):
            numeric_level = logging.INFO
        
        # Use force=True for Python 3.8+, fallback for older versions
        try:
            logging.basicConfig(
                level=numeric_level,
                format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
                handlers=[
                    logging.FileHandler(
                        LOG_FILE,
                        mode='a',
                        encoding='utf-8'
                    ),
                    logging.StreamHandler()
                ],
                force=True  # Force reconfiguration if already configured (Python 3.8+)
            )
        except TypeError:
            # Fallback for Python < 3.8 (force parameter not available)
            logging.basicConfig(
                level=numeric_level,
                format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
                handlers=[
                    logging.FileHandler(
                        LOG_FILE,
                        mode='a',
                        encoding='utf-8'
                    ),
                    logging.StreamHandler()
                ]
            )
        
        # Get the root logger and ensure it flushes immediately
        root_logger = logging.getLogger()
        for handler in root_logger.handlers:
            if isinstance(handler, logging.FileHandler):
                handler.setLevel(numeric_level)
        
        logging.info("=" * 80)
        logging.info(f"Application started - Logging initialized (Level: {LOG_LEVEL})")
        logging.info("=" * 80)
    
    @staticmethod
    def save_to_csv(data: Dict[str, Any]) -> None:
        """Save extraction details to CSV file.
        
        Appends extraction data to 'extraction_history.csv'. Creates the file
        with headers if it doesn't exist.
        
        Args:
            data: Dictionary containing extraction details. Keys should match
                  CSV column names (timestamp, filename, method, time_taken,
                  accuracy_score, characters_extracted, words_extracted).
                  
        Note:
            Logs errors but does not raise exceptions, allowing the application
            to continue even if CSV writing fails.
        """
        csv_file = LoggingManager.CSV_FILE
        file_exists = os.path.isfile(csv_file)
        
        # Define exact column order to match CSV header
        fieldnames = [
            'timestamp', 'filename', 'method', 'endpoint', 'extraction_time_taken', 'total_time_taken',
            'document_type', 'document_type_detection_time_taken', 'mapping_time_taken',
            'summary_time_taken', 'extraction_accuracy', 'document_type_detection_confidence',
            'total_words', 'total_characters', 'error_message'
        ]
        
        try:
            with open(csv_file, 'a', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
                if not file_exists:
                    writer.writeheader()
                # Write row with all fields in correct order
                writer.writerow({field: data.get(field, 'N/A') for field in fieldnames})
            logging.info(f"Data saved to CSV: {data.get('filename', 'unknown')}")
        except Exception as e:
            logging.error(f"Error saving to CSV: {str(e)}", exc_info=True)
    
    @staticmethod
    def log_extraction_details(
        filename: str,
        method: str,
        extraction_time: float,
        total_time: float,
        accuracy_score: float,
        char_count: int,
        word_count: int,
        document_type: str = None,
        document_type_detection_time: float = 0.0,
        document_type_detection_confidence: float = None,
        error_message: str = None,
        summarization_time: float = 0.0,
        endpoint: str = None
    ) -> None:
        """Log extraction details to both logger and CSV file.
        
        Creates a comprehensive log entry with all extraction metadata and saves it to both
        the application log file and the extraction history CSV file.
        
        Args:
            filename: Name of the processed file.
            method: Extraction method used (e.g., "Native", "AI OCR", "Hybrid").
            extraction_time: Time taken for text extraction only in seconds.
            total_time: Total time taken (extraction + detection + mapping + summarization) in seconds.
            accuracy_score: Extraction accuracy score (0.0-100.0).
            char_count: Number of characters extracted.
            word_count: Number of words extracted.
            document_type: Detected document type (e.g., "invoice", "receipt", "others").
            document_type_detection_time: Time taken for document type detection in seconds.
            document_type_detection_confidence: Confidence score for document type detection (0.0-100.0).
            error_message: Error message if extraction failed, None otherwise.
            summarization_time: Time taken for summarization in seconds (default: 0.0).
            endpoint: API endpoint used (e.g., "/extract-text", "/extract-template", "/extract-summary").
        """
        timestamp = datetime.datetime.now().isoformat()
        
        # Calculate mapping time (total - extraction - detection - summarization)
        mapping_time = max(0.0, total_time - extraction_time - document_type_detection_time - summarization_time)
        
        # Format confidence values
        extraction_accuracy = f"{accuracy_score:.1f}%"
        detection_confidence = f"{document_type_detection_confidence:.1f}%" if document_type_detection_confidence is not None else "N/A"
        
        # Prepare comprehensive log entry
        # IMPORTANT: Maintain exact column order to match CSV header
        log_entry = {
            'timestamp': timestamp,
            'filename': filename,
            'method': method,
            'endpoint': endpoint if endpoint else "N/A",
            'extraction_time_taken': f"{extraction_time:.2f}s",
            'total_time_taken': f"{total_time:.2f}s",
            'document_type': document_type if document_type else "N/A",
            'document_type_detection_time_taken': f"{document_type_detection_time:.2f}s",
            'mapping_time_taken': f"{mapping_time:.2f}s",
            'summary_time_taken': f"{summarization_time:.2f}s",
            'extraction_accuracy': extraction_accuracy,
            'document_type_detection_confidence': detection_confidence,
            'total_words': word_count,
            'total_characters': char_count,
            'error_message': error_message if error_message else "N/A"
        }
        
        # Ensure all required columns are present (defensive check)
        # This should never happen if log_entry is created correctly above, but adding as safety check
        required_columns = [
            'timestamp', 'filename', 'method', 'endpoint', 'extraction_time_taken', 'total_time_taken',
            'document_type', 'document_type_detection_time_taken', 'mapping_time_taken',
            'summary_time_taken', 'extraction_accuracy', 'document_type_detection_confidence',
            'total_words', 'total_characters', 'error_message'
        ]
        for col in required_columns:
            if col not in log_entry:
                logging.warning(f"Missing CSV column '{col}' in log entry for {filename}, using default value")
                # Set appropriate defaults based on column type
                if col in ['document_type', 'document_type_detection_confidence', 'error_message']:
                    log_entry[col] = "N/A"
                elif col in ['total_words', 'total_characters']:
                    log_entry[col] = 0
                elif 'time_taken' in col or col == 'extraction_accuracy':
                    log_entry[col] = "0.00s" if 'time_taken' in col else "0.0%"
                else:
                    log_entry[col] = "N/A"
        
        # Create detailed log message for extraction_log.log
        log_message = f"""
{'='*80}
EXTRACTION COMPLETED
{'='*80}
TimeStamp: {timestamp}
FileName: {filename}
Method: {method}
Endpoint: {endpoint if endpoint else 'N/A'}
ExtractionTimeTaken: {extraction_time:.2f}s
TotalTimeTaken: {total_time:.2f}s
DocumentType: {document_type if document_type else 'N/A'}
DocumentTypeDetectionTimeTaken: {document_type_detection_time:.2f}s
MappingTimeTaken: {mapping_time:.2f}s
SummaryTimeTaken: {summarization_time:.2f}s
ExtractionAccuracy: {extraction_accuracy}
DocumentTypeDetectionConfidence: {detection_confidence}
Total Words: {word_count}
Total Characters: {char_count}
Error Message: {error_message if error_message else 'None'}
{'='*80}
"""
        
        if error_message:
            logging.error(log_message)
        else:
            logging.info(log_message)
        
        # Save to CSV
        LoggingManager.save_to_csv(log_entry)


# ============================================================================
# Global singleton instance for backward compatibility
# ============================================================================

_logging_manager = LoggingManager()


# ============================================================================
# Function-based API for backward compatibility
# ============================================================================

def setup_logging() -> None:
    """Configure logging system for the application.
    
    Backward compatibility function that delegates to LoggingManager.
    """
    _logging_manager.setup_logging()


def save_to_csv(data: Dict[str, Any]) -> None:
    """Save extraction details to CSV file.
    
    Backward compatibility function that delegates to LoggingManager.
    
    Args:
        data: Dictionary containing extraction details.
    """
    _logging_manager.save_to_csv(data)


def log_extraction_details(
    filename: str,
    method: str,
    extraction_time: float,
    total_time: float,
    accuracy_score: float,
    char_count: int,
    word_count: int,
    document_type: str = None,
    document_type_detection_time: float = 0.0,
    document_type_detection_confidence: float = None,
    error_message: str = None,
    summarization_time: float = 0.0,
    endpoint: str = None
) -> None:
    """Log extraction details to both logger and CSV file.
    
    Backward compatibility function that delegates to LoggingManager.
    
    Args:
        filename: Name of the processed file.
        method: Extraction method used.
        extraction_time: Time taken for text extraction only in seconds.
        total_time: Total time taken (extraction + detection + mapping + summarization) in seconds.
        accuracy_score: Extraction accuracy score (0.0-100.0).
        char_count: Number of characters extracted.
        word_count: Number of words extracted.
        document_type: Detected document type (e.g., "invoice", "receipt", "others").
        document_type_detection_time: Time taken for document type detection in seconds.
        document_type_detection_confidence: Confidence score for document type detection (0.0-100.0).
        error_message: Error message if extraction failed, None otherwise.
        summarization_time: Time taken for summarization in seconds (default: 0.0).
        endpoint: API endpoint used (e.g., "/extract-text", "/extract-template", "/extract-summary").
    """
    _logging_manager.log_extraction_details(
        filename, method, extraction_time, total_time, accuracy_score, char_count, word_count,
        document_type, document_type_detection_time, document_type_detection_confidence, error_message, summarization_time, endpoint
    )
