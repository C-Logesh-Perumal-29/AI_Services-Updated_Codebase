"""DOCX to PDF conversion utilities.

This module provides functions for converting DOCX files to PDF format
using LibreOffice in headless mode.
"""

import logging
import os
import subprocess
from pathlib import Path


class DOCXConverter:
    """Utility class for DOCX to PDF conversion.
    
    Provides methods for converting DOCX files to PDF format using
    LibreOffice in headless mode.
    """
    
    LIBREOFFICE_PATH: str = r"C:\Program Files\LibreOffice\program\soffice.exe"
    """Default path to LibreOffice executable on Windows."""
    
    CONVERSION_TIMEOUT: int = 30
    """Timeout in seconds for conversion operation."""
    
    @staticmethod
    def convert_docx_to_pdf_libreoffice(docx_path: str, pdf_path: str) -> bool:
        """Convert DOCX file to PDF using LibreOffice.
        
        Uses LibreOffice in headless mode to convert a DOCX file to PDF format.
        The conversion is performed in a temporary directory, and the resulting
        PDF is moved to the specified output path.
        
        Args:
            docx_path: Path to the input DOCX file.
            pdf_path: Path where the output PDF file should be saved.
            
        Returns:
            bool: True if conversion succeeded and PDF file exists at pdf_path,
                  False otherwise.
                  
        Note:
            Requires LibreOffice to be installed at the default Windows path:
            C:\\Program Files\\LibreOffice\\program\\soffice.exe
            The conversion has a 30-second timeout.
        """
        temp_dir = os.path.dirname(pdf_path)
        libreoffice_path = DOCXConverter.LIBREOFFICE_PATH
        
        if not os.path.exists(libreoffice_path):
            logging.error(
                f"LibreOffice not found at {libreoffice_path}. "
                "Please install LibreOffice."
            )
            return False
        
        if not os.path.exists(docx_path):
            logging.error(f"DOCX file not found: {docx_path}")
            return False
        
        try:
            result = subprocess.run(
                [
                    libreoffice_path,
                    '--headless',
                    '--convert-to', 'pdf',
                    '--outdir', temp_dir,
                    docx_path
                ],
                capture_output=True,
                text=True,
                check=True,
                timeout=DOCXConverter.CONVERSION_TIMEOUT
            )
            
            docx_name = Path(docx_path).stem
            generated_pdf = os.path.join(temp_dir, f"{docx_name}.pdf")
            
            if generated_pdf != pdf_path and os.path.exists(generated_pdf):
                os.rename(generated_pdf, pdf_path)
            
            if os.path.exists(pdf_path):
                logging.info(f"Successfully converted {docx_path} to {pdf_path}")
                return True
            else:
                logging.error(f"PDF file was not created at {pdf_path}")
                return False
            
        except subprocess.TimeoutExpired:
            logging.error(
                f"LibreOffice conversion timed out after "
                f"{DOCXConverter.CONVERSION_TIMEOUT} seconds"
            )
            return False
        except subprocess.CalledProcessError as e:
            logging.error(
                f"LibreOffice conversion failed with return code {e.returncode}: {e.stderr}"
            )
            return False
        except OSError as e:
            logging.error(f"OS error during LibreOffice conversion: {str(e)}")
            return False
        except Exception as e:
            logging.error(f"Unexpected error during LibreOffice conversion: {str(e)}")
            return False


# ============================================================================
# Global singleton instance for backward compatibility
# ============================================================================

_docx_converter = DOCXConverter()


# ============================================================================
# Function-based API for backward compatibility
# ============================================================================

def convert_docx_to_pdf_libreoffice(docx_path: str, pdf_path: str) -> bool:
    """Convert DOCX file to PDF using LibreOffice.
    
    Backward compatibility function that delegates to DOCXConverter.
    
    Args:
        docx_path: Path to the input DOCX file.
        pdf_path: Path where the output PDF file should be saved.
        
    Returns:
        bool: True if conversion succeeded, False otherwise.
    """
    return _docx_converter.convert_docx_to_pdf_libreoffice(docx_path, pdf_path)
