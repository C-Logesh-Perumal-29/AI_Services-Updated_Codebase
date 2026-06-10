"""File utility functions for file operations.

This module provides utilities for file cleanup and time formatting.
"""

import logging
import os
import time


class FileUtils:
    """Utility class for file operations.
    
    Provides methods for file cleanup and time formatting.
    """
    
    @staticmethod
    def cleanup_file(file_path: str, max_retries: int = 3) -> None:
        """Safely delete a file with retry logic.
        
        Attempts to delete a file with multiple retries to handle
        cases where the file may be temporarily locked by another process.
        
        Args:
            file_path: Path to the file to delete.
            max_retries: Maximum number of deletion attempts (default: 3).
            
        Note:
            Logs warnings if deletion fails but does not raise exceptions.
            This allows the application to continue even if cleanup fails.
        """
        if not file_path or not os.path.exists(file_path):
            return
        
        for attempt in range(max_retries):
            try:
                os.unlink(file_path)
                break
            except PermissionError:
                if attempt < max_retries - 1:
                    time.sleep(0.1)
                else:
                    logging.warning(
                        f"Could not delete temporary file after {max_retries} attempts: {file_path}"
                    )
            except OSError as e:
                logging.warning(f"Error deleting file {file_path}: {str(e)}")
                break
            except Exception as e:
                logging.warning(f"Unexpected error deleting file {file_path}: {str(e)}")
                break
    
    @staticmethod
    def format_time(seconds: float) -> str:
        """Format time duration in a human-readable format.
        
        Converts seconds to a formatted string with appropriate units:
        - Milliseconds for durations < 1 second
        - Seconds for durations < 60 seconds
        - Minutes and seconds for longer durations
        
        Args:
            seconds: Time duration in seconds (can be fractional).
            
        Returns:
            str: Formatted time string (e.g., "1.23ms", "45.67s", "2m 30.50s").
        """
        if seconds < 1:
            return f"{seconds * 1000:.2f}ms"
        elif seconds < 60:
            return f"{seconds:.2f}s"
        else:
            minutes = int(seconds // 60)
            secs = seconds % 60
            return f"{minutes}m {secs:.2f}s"


# ============================================================================
# Global singleton instance for backward compatibility
# ============================================================================

_file_utils = FileUtils()


# ============================================================================
# Function-based API for backward compatibility
# ============================================================================

def cleanup_file(file_path: str, max_retries: int = 3) -> None:
    """Safely delete a file with retry logic.
    
    Backward compatibility function that delegates to FileUtils.
    
    Args:
        file_path: Path to the file to delete.
        max_retries: Maximum number of deletion attempts (default: 3).
    """
    _file_utils.cleanup_file(file_path, max_retries)


def format_time(seconds: float) -> str:
    """Format time duration in a human-readable format.
    
    Backward compatibility function that delegates to FileUtils.
    
    Args:
        seconds: Time duration in seconds (can be fractional).
        
    Returns:
        str: Formatted time string.
    """
    return _file_utils.format_time(seconds)


def get_file_extension(file_path: str) -> str:
    """Get file extension from file path.
    
    Args:
        file_path: Path to the file.
        
    Returns:
        str: File extension in lowercase without the dot (e.g., 'jpg', 'pdf').
             Returns empty string if no extension found.
    """
    if not file_path:
        return ""
    _, ext = os.path.splitext(file_path)
    return ext.lstrip('.').lower() if ext else ""


def ensure_directory_exists(dir_path: str) -> None:
    """Create directory if it doesn't exist.
    
    Args:
        dir_path: Path to the directory to create.
        
    Raises:
        OSError: If directory creation fails.
    """
    if dir_path and not os.path.exists(dir_path):
        os.makedirs(dir_path, exist_ok=True)
        logging.debug(f"Created directory: {dir_path}")


def is_supported_file(file_path: str) -> bool:
    """Check if file is supported for processing.
    
    Args:
        file_path: Path to the file to check.
        
    Returns:
        bool: True if file extension is supported, False otherwise.
    """
    if not file_path:
        return False
    
    ext = get_file_extension(file_path)
    supported_extensions = {
        'pdf', 'docx', 'jpg', 'jpeg', 'png', 'bmp', 'gif', 'webp', 'tif', 'tiff'
    }
    return ext in supported_extensions
