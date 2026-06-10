"""Image extraction service.

This module provides image processing functionality using AI-powered OCR
for extracting text from image files.
"""

import logging
import os
import tempfile
import time
from typing import Tuple

from PIL import Image, UnidentifiedImageError

from services.ai import extract_with_ai


class ImageExtractor:
    """Service class for image text extraction.
    
    Provides image processing functionality using AI-powered OCR
    for extracting text from image files.
    """
    
    def process_hybrid(self, image_path: str) -> Tuple[str, float, float, float]:
        """Process image files with AI OCR and return accuracy metrics.
        
        Extracts text from image files using AI-powered OCR and returns
        the extracted text along with timing and confidence metrics.
        
        Supports multi-page TIFF files (processes all pages) and multi-frame
        GIF files (processes first frame only).
        
        Args:
            image_path: Path to the image file to process.
            
        Returns:
            Tuple[str, float, float, float]: A tuple containing:
                - Extracted text (str)
                - Total processing time in seconds (float)
                - Extraction time in seconds (float, same as total for images)
                - Confidence score (0.0-100.0) (float)
                
        Raises:
            ValueError: If image file is corrupted or unsupported.
            IOError: If image file cannot be read.
        """
        start_time = time.time()
        
        # Get file extension to determine processing strategy
        file_ext = os.path.splitext(image_path)[1].lower().lstrip('.')
        
        try:
            # Handle multi-page TIFF files
            if file_ext in ['tif', 'tiff']:
                result, confidence = self._process_tiff(image_path)
            # Handle multi-frame GIF files (first frame only)
            elif file_ext == 'gif':
                result, confidence = self._process_gif(image_path)
            # Handle standard image formats (single page/frame)
            else:
                result, confidence = extract_with_ai(image_path)
        except UnidentifiedImageError as e:
            logging.error(f"Unsupported or corrupted image file: {image_path}. Error: {str(e)}")
            raise ValueError(f"Unsupported or corrupted image file: {str(e)}")
        except IOError as e:
            logging.error(f"Error reading image file: {image_path}. Error: {str(e)}")
            raise IOError(f"Cannot read image file: {str(e)}")
        except Exception as e:
            logging.error(f"Unexpected error processing image: {image_path}. Error: {str(e)}", exc_info=True)
            raise ValueError(f"Error processing image: {str(e)}")
        
        elapsed_time = time.time() - start_time
        return result, elapsed_time, elapsed_time, float(confidence)
    
    def _process_tiff(self, image_path: str) -> Tuple[str, float]:
        """Process multi-page TIFF files.
        
        Iterates through all pages in a TIFF file and extracts text from each.
        Combines all extracted text with page separators.
        
        Args:
            image_path: Path to the TIFF file.
            
        Returns:
            Tuple[str, float]: (combined_text, average_confidence) tuple.
        """
        all_text_parts = []
        all_confidences = []
        temp_files_to_cleanup = []
        
        try:
            img = Image.open(image_path)
            
            # Check if it's a multi-page TIFF
            page_count = 0
            try:
                while True:
                    # Save current page to temporary file for processing
                    temp_file = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
                    temp_file_path = temp_file.name
                    temp_file.close()
                    temp_files_to_cleanup.append(temp_file_path)
                    
                    # Save current page as PNG
                    img.save(temp_file_path, "PNG")
                    
                    # Process current page
                    page_text, confidence = extract_with_ai(temp_file_path)
                    
                    if page_text and not page_text.startswith("[Error"):
                        all_text_parts.append(page_text)
                        all_confidences.append(float(confidence))
                        page_count += 1
                    else:
                        logging.warning(f"TIFF page {page_count + 1} extraction failed or returned error")
                        all_text_parts.append(f"[Page {page_count + 1} - Extraction failed]")
                        all_confidences.append(0.0)
                        page_count += 1
                    
                    # Try to move to next page
                    try:
                        img.seek(img.tell() + 1)
                    except EOFError:
                        # No more pages
                        break
            except Exception as e:
                logging.error(f"Error processing TIFF pages: {str(e)}", exc_info=True)
                if page_count == 0:
                    # If we couldn't process any pages, try processing as single image
                    logging.warning("Failed to process TIFF as multi-page, trying as single image")
                    result, confidence = extract_with_ai(image_path)
                    return result, float(confidence)
            
            # Cleanup temporary files
            for temp_file_path in temp_files_to_cleanup:
                try:
                    if os.path.exists(temp_file_path):
                        os.unlink(temp_file_path)
                except Exception as e:
                    logging.warning(f"Could not delete temporary file {temp_file_path}: {str(e)}")
            
            if not all_text_parts:
                logging.warning(f"No text extracted from TIFF file: {image_path}")
                return "", 0.0
            
            # Combine text from all pages with page separators
            combined_text = "\n\n".join([
                f"--- Page {i+1} ---\n{text}" 
                for i, text in enumerate(all_text_parts)
            ])
            
            # Calculate average confidence
            avg_confidence = (
                sum(all_confidences) / len(all_confidences)
                if all_confidences else 0.0
            )
            
            logging.info(f"Processed {page_count} page(s) from TIFF file: {image_path}")
            return combined_text, float(avg_confidence)
            
        except Exception as e:
            # Cleanup temporary files on error
            for temp_file_path in temp_files_to_cleanup:
                try:
                    if os.path.exists(temp_file_path):
                        os.unlink(temp_file_path)
                except Exception:
                    pass
            raise
    
    def _process_gif(self, image_path: str) -> Tuple[str, float]:
        """Process GIF files (first frame only).
        
        Extracts the first frame from a GIF file and processes it.
        Multi-frame GIFs are supported but only the first frame is processed.
        
        Args:
            image_path: Path to the GIF file.
            
        Returns:
            Tuple[str, float]: (extracted_text, confidence) tuple.
        """
        temp_file_path = None
        try:
            img = Image.open(image_path)
            
            # Ensure we're on the first frame (seek to frame 0)
            img.seek(0)
            
            # Check if it's a multi-frame GIF
            try:
                img.seek(1)
                is_multi_frame = True
                img.seek(0)  # Reset to first frame
            except EOFError:
                is_multi_frame = False
            
            if is_multi_frame:
                logging.info(f"Multi-frame GIF detected: {image_path}. Processing first frame only.")
            
            # Save first frame to temporary PNG file for processing
            temp_file = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
            temp_file_path = temp_file.name
            temp_file.close()
            
            # Save first frame as PNG
            img.save(temp_file_path, "PNG")
            
            # Process first frame
            result, confidence = extract_with_ai(temp_file_path)
            
            return result, float(confidence)
            
        except Exception as e:
            logging.error(f"Error processing GIF file: {image_path}. Error: {str(e)}", exc_info=True)
            raise
        finally:
            # Cleanup temporary file
            if temp_file_path and os.path.exists(temp_file_path):
                try:
                    os.unlink(temp_file_path)
                except Exception as e:
                    logging.warning(f"Could not delete temporary GIF frame file {temp_file_path}: {str(e)}")


# ============================================================================
# Global singleton instance for backward compatibility
# ============================================================================

_image_extractor = ImageExtractor()


# ============================================================================
# Function-based API for backward compatibility
# ============================================================================

def process_image_hybrid(image_path: str) -> Tuple[str, float, float, float]:
    """Process image files with AI OCR and return accuracy metrics.
    
    Backward compatibility function that delegates to ImageExtractor.
    
    Args:
        image_path: Path to the image file to process.
        
    Returns:
        Tuple[str, float, float, float]: (text, total_time, extraction_time, confidence) tuple.
    """
    return _image_extractor.process_hybrid(image_path)
