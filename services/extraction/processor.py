"""Document processing orchestrator.

This module provides high-level document processing functions that
orchestrate different extraction strategies based on document characteristics.
"""

import time
from typing import Optional, Tuple

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c

from .docx_extractor import extract_docx_native
from .image_extractor import process_image_hybrid
from .pdf_extractor import (
    extract_pdf_ai,
    extract_pdf_native,
    extract_pdf_page_level_hybrid,
    extract_pdf_page_level_hybrid_enhanced,
)


class DocumentProcessor:
    """Orchestrator class for document processing.
    
    Provides high-level document processing functions that orchestrate
    different extraction strategies based on document characteristics.
    """
    
    def process_pdf_hybrid(
        self,
        pdf_path: str
    ) -> Tuple[str, float, float, str, float]:
        """PDF processing with three strategies and accuracy scoring.
        
        Analyzes the first 5 pages to determine the best extraction strategy:
        - Native extraction if all pages have sufficient text
        - AI OCR if all pages are image-based
        - Hybrid page-level processing for mixed content
        
        Args:
            pdf_path: Path to the PDF file to process.
            
        Returns:
            Tuple[str, float, float, str, float]: A tuple containing:
                - Extracted text (str)
                - Total processing time in seconds (float)
                - Extraction time in seconds (float)
                - Extraction method name (str)
                - Accuracy score (0.0-100.0) (float)
        """
        start_time = time.time()
        
        document = None
        try:
            document = pdfium.PdfDocument(pdf_path)
            total_pages = len(document)
            
            text_pages = 0
            image_pages = 0
            
            for page_num in range(min(5, total_pages)):
                page = document.get_page(page_num)
                textpage = page.get_textpage()
                text = textpage.get_text_range()
                text = text.strip() if text else ""
                if len(text) > 50:
                    text_pages += 1
                else:
                    image_pages += 1
        finally:
            if document:
                try:
                    document.close()
                except Exception:
                    pass
        
        accuracy = 0.0
        
        if text_pages == 5:
            result, extraction_time, accuracy = extract_pdf_native(pdf_path)
            method = "Native"
        elif image_pages == 5:
            result, extraction_time, accuracy = extract_pdf_ai(pdf_path)
            method = "AI"
        else:
            result, extraction_time, native_pages, ai_pages, accuracy = (
                extract_pdf_page_level_hybrid(pdf_path)
            )
            method = "Hybrid"
        
        elapsed_time = time.time() - start_time
        
        return result, elapsed_time, extraction_time, method, float(accuracy)
    
    def process_pdf_hybrid_enhanced(
        self,
        pdf_path: str,
        embedded_images_save_dir: Optional[str] = None,
    ) -> Tuple[str, float, float, str, float]:
        """Enhanced PDF processing with embedded image support and accuracy.
        
        Uses enhanced hybrid extraction that processes embedded images
        within PDF pages. Falls back to standard hybrid if no images detected.
        
        Args:
            pdf_path: Path to the PDF file to process.
            embedded_images_save_dir: Optional directory to persist PDF embedded PNGs (batch).
            
        Returns:
            Tuple[str, float, float, str, float]: A tuple containing:
                - Extracted text (str)
                - Total processing time in seconds (float)
                - Extraction time in seconds (float)
                - Extraction method name (str)
                - Accuracy score (0.0-100.0) (float)
        """
        start_time = time.time()
        
        document = None
        try:
            document = pdfium.PdfDocument(pdf_path)
            total_pages = len(document)
            
            total_images = 0
            for page_num in range(min(3, total_pages)):
                page = document.get_page(page_num)
                # Filter objects to get only image objects
                image_objects = list(page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE]))
                total_images += len(image_objects)
        finally:
            if document:
                try:
                    document.close()
                except Exception:
                    pass
        
        accuracy = 0.0
        method = ""
        result = ""
        extraction_time = 0.0
        
        if total_images > 0:
            result, extraction_time, native_pages, ai_pages, images_extracted, accuracy = (
                extract_pdf_page_level_hybrid_enhanced(
                    pdf_path,
                    embedded_images_save_dir=embedded_images_save_dir,
                )
            )
            method = "Enhanced Hybrid"
        else:
            result, total_time, extraction_time, method, accuracy = (
                self.process_pdf_hybrid(pdf_path)
            )
        
        elapsed_time = time.time() - start_time
        
        return result, elapsed_time, extraction_time, method, float(accuracy)
    
    def process_docx_hybrid(
        self,
        docx_path: str,
        embedded_images_save_dir: Optional[str] = None,
    ) -> Tuple[str, float, float, int, float]:
        """Smart DOCX processing with accuracy scoring.
        
        Extracts text from DOCX files including embedded images processed
        with AI OCR.
        
        Args:
            docx_path: Path to the DOCX file to process.
            embedded_images_save_dir: Optional directory to copy unpacked images (batch).
            
        Returns:
            Tuple[str, float, float, int, float]: A tuple containing:
                - Extracted text (str)
                - Total processing time in seconds (float)
                - Extraction time in seconds (float)
                - Number of images extracted (int)
                - Weighted accuracy score (0.0-100.0) (float)
        """
        start_time = time.time()
        result, extraction_time, image_count, accuracy = extract_docx_native(
            docx_path,
            embedded_images_save_dir=embedded_images_save_dir,
        )
        total_time = time.time() - start_time
        return result, total_time, extraction_time, image_count, float(accuracy)
    
    def process_file(
        self,
        file_path: str,
        file_type: str,
        embedded_images_save_dir: Optional[str] = None,
    ) -> Tuple[str, float, float, str, float]:
        """Main function to process any supported file type with accuracy.
            
        Routes file processing to the appropriate extraction function
        based on file type.
        
        Args:
            file_path: Path to the file to process.
            file_type: File type extension ('pdf', 'docx', or image format).
            embedded_images_save_dir: Optional directory for embedded image persistence (batch).
            
        Returns:
            Tuple[str, float, float, str, float]: A tuple containing:
                - Extracted text (str)
                - Total processing time in seconds (float)
                - Extraction time in seconds (float)
                - Extraction method name (str)
                - Accuracy score (0.0-100.0) (float)
                
        Raises:
            ValueError: If file_type is not supported.
        """
        if file_type == 'pdf':
            result, total_time, extraction_time, method, accuracy = (
                self.process_pdf_hybrid_enhanced(
                    file_path,
                    embedded_images_save_dir=embedded_images_save_dir,
                )
            )
            return result, total_time, extraction_time, method, accuracy
        elif file_type == 'docx':
            result, total_time, extraction_time, image_count, accuracy = (
                self.process_docx_hybrid(
                    file_path,
                    embedded_images_save_dir=embedded_images_save_dir,
                )
            )
            return result, total_time, extraction_time, "DOCX Hybrid", accuracy
        elif file_type in ['jpg', 'jpeg', 'png', 'webp', 'bmp', 'gif', 'tif', 'tiff']:
            result, total_time, extraction_time, accuracy = (
                process_image_hybrid(file_path)
            )
            return result, total_time, extraction_time, "AI OCR", accuracy
        else:
            raise ValueError(f"Unsupported file type: {file_type}")


# ============================================================================
# Global singleton instance for backward compatibility
# ============================================================================

_document_processor = DocumentProcessor()


# ============================================================================
# Function-based API for backward compatibility
# ============================================================================

def process_pdf_hybrid(
    pdf_path: str
) -> Tuple[str, float, float, str, float]:
    """PDF processing with three strategies and accuracy scoring.
    
    Backward compatibility function that delegates to DocumentProcessor.
    
    Args:
        pdf_path: Path to the PDF file to process.
        
    Returns:
        Tuple[str, float, float, str, float]: (text, total_time, extraction_time, method, accuracy) tuple.
    """
    return _document_processor.process_pdf_hybrid(pdf_path)


def process_pdf_hybrid_enhanced(
    pdf_path: str,
    embedded_images_save_dir: Optional[str] = None,
) -> Tuple[str, float, float, str, float]:
    """Enhanced PDF processing with embedded image support and accuracy.
    
    Backward compatibility function that delegates to DocumentProcessor.
    
    Args:
        pdf_path: Path to the PDF file to process.
        
    Returns:
        Tuple[str, float, float, str, float]: (text, total_time, extraction_time, method, accuracy) tuple.
    """
    return _document_processor.process_pdf_hybrid_enhanced(
        pdf_path,
        embedded_images_save_dir=embedded_images_save_dir,
    )


def process_docx_hybrid(
    docx_path: str,
    embedded_images_save_dir: Optional[str] = None,
) -> Tuple[str, float, float, int, float]:
    """Smart DOCX processing with accuracy scoring.
    
    Backward compatibility function that delegates to DocumentProcessor.
    
    Args:
        docx_path: Path to the DOCX file to process.
        
    Returns:
        Tuple[str, float, float, int, float]: (text, total_time, extraction_time, image_count, accuracy) tuple.
    """
    return _document_processor.process_docx_hybrid(
        docx_path,
        embedded_images_save_dir=embedded_images_save_dir,
    )


def process_file(
    file_path: str,
    file_type: str,
    embedded_images_save_dir: Optional[str] = None,
) -> Tuple[str, float, float, str, float]:
    """Main function to process any supported file type with accuracy.
        
    Backward compatibility function that delegates to DocumentProcessor.
    
    Args:
        file_path: Path to the file to process.
        file_type: File type extension ('pdf', 'docx', or image format).
        
    Returns:
        Tuple[str, float, float, str, float]: (text, total_time, extraction_time, method, accuracy) tuple.
        
    Raises:
        ValueError: If file_type is not supported.
    """
    return _document_processor.process_file(
        file_path,
        file_type,
        embedded_images_save_dir=embedded_images_save_dir,
    )
