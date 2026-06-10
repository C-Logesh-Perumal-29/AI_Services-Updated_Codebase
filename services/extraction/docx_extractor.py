"""DOCX extraction service.

This module provides text extraction functionality for DOCX files,
including support for embedded images that are processed with AI OCR.
"""

import logging
import os
import shutil
import tempfile
import time
from typing import Optional, Tuple

import docx2txt
from docx import Document

from config import EMBEDDED_IMAGE_COUNT
from services.ai import extract_with_ai
from utils import (
    calculate_native_extraction_accuracy,
    cleanup_file,
)


class DOCXExtractor:
    """Service class for DOCX text extraction.
    
    Provides text extraction from DOCX files including embedded images
    that are processed with AI OCR.
    """
    
    def extract_native(
        self,
        docx_path: str,
        embedded_images_save_dir: Optional[str] = None,
    ) -> Tuple[str, float, int, float]:
        """Extract text and embedded images from DOCX with accuracy scoring.
        
        Extracts text from DOCX paragraphs and tables, and processes any
        embedded images using AI OCR. Calculates a weighted accuracy score
        based on native text and AI-extracted image text.
        
        Args:
            docx_path: Path to the DOCX file to process.
            embedded_images_save_dir: If set, copies each unpacked image here before OCR.
            
        Returns:
            Tuple[str, float, int, float]: A tuple containing:
                - Extracted text (str) - includes both native text and image text
                - Processing time in seconds (float)
                - Number of images extracted (int)
                - Weighted accuracy score (0.0-100.0) (float)
                
        Note:
            Creates a temporary directory for extracting embedded images.
            The directory is cleaned up after processing.
        """
        start_time = time.time()
        
        text_parts = []
        native_text_parts = []
        ai_confidences = []
        
        doc = Document(docx_path)
        
        for paragraph in doc.paragraphs:
            if paragraph.text.strip():
                text_parts.append(paragraph.text)
                native_text_parts.append(paragraph.text)
        
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    if cell.text.strip():
                        text_parts.append(cell.text)
                        native_text_parts.append(cell.text)
        
        temp_dir = tempfile.mkdtemp()
        image_count = 0
        source_stem = os.path.splitext(os.path.basename(docx_path))[0]
        try:
            docx2txt.process(docx_path, temp_dir)
            
            image_files = [
                f for f in os.listdir(temp_dir)
                if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif'))
            ]
            image_files = sorted(image_files)
            limit = EMBEDDED_IMAGE_COUNT
            n_images = len(image_files)
            if n_images > limit:
                logging.info(
                    f"Processing {limit} of {n_images} embedded images from DOCX "
                    f"(EMBEDDED_IMAGE_COUNT={limit}; DOCX extractor has no per-page mapping)"
                )
            image_files = image_files[:limit]
            
            for img_file in image_files:
                img_path = os.path.join(temp_dir, img_file)
                try:
                    if embedded_images_save_dir:
                        os.makedirs(embedded_images_save_dir, exist_ok=True)
                        safe_name = os.path.basename(img_file)
                        dest_path = os.path.join(
                            embedded_images_save_dir,
                            f"{source_stem}__{safe_name}",
                        )
                        shutil.copy2(img_path, dest_path)
                    image_text, confidence = extract_with_ai(img_path)
                    if image_text.strip():
                        text_parts.append(f"[Image: {img_file}]\n{image_text}")
                        ai_confidences.append(float(confidence))
                        image_count += 1
                except Exception as e:
                    logging.warning(
                        f"Error processing embedded image {img_file}: {str(e)}"
                    )
                    text_parts.append(f"[Image: {img_file} - Processing failed]")
                    ai_confidences.append(0.0)
        except Exception as e:
            logging.error(f"Error extracting images from DOCX: {str(e)}")
        finally:
            # Cleanup temporary directory
            try:
                for file in os.listdir(temp_dir):
                    file_path = os.path.join(temp_dir, file)
                    cleanup_file(file_path)
                os.rmdir(temp_dir)
            except OSError as e:
                logging.warning(f"Error cleaning up temp directory: {str(e)}")
        
        result = "\n".join(text_parts)
        elapsed_time = time.time() - start_time
        
        native_text = "\n".join(native_text_parts)
        native_chars = len(native_text)
        total_chars = len(result)
        
        if total_chars > 0:
            native_weight = native_chars / total_chars
            ai_weight = 1 - native_weight
            
            native_accuracy = calculate_native_extraction_accuracy(native_text)
            ai_accuracy = (
                sum(ai_confidences) / len(ai_confidences)
                if ai_confidences else 0.0
            )
            
            weighted_accuracy = (
                (native_accuracy * native_weight) +
                (ai_accuracy * ai_weight)
            )
        else:
            weighted_accuracy = 0.0
        
        return result, elapsed_time, image_count, float(weighted_accuracy)


# ============================================================================
# Global singleton instance for backward compatibility
# ============================================================================

_docx_extractor = DOCXExtractor()


# ============================================================================
# Function-based API for backward compatibility
# ============================================================================

def extract_docx_native(
    docx_path: str,
    embedded_images_save_dir: Optional[str] = None,
) -> Tuple[str, float, int, float]:
    """Extract text and embedded images from DOCX with accuracy scoring.
    
    Backward compatibility function that delegates to DOCXExtractor.
    
    Args:
        docx_path: Path to the DOCX file to process.
        
    Returns:
        Tuple[str, float, int, float]: (text, time, image_count, accuracy) tuple.
    """
    return _docx_extractor.extract_native(
        docx_path,
        embedded_images_save_dir=embedded_images_save_dir,
    )
