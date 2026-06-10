"""PDF extraction service.

This module provides PDF text extraction functionality using multiple strategies:
- Native extraction using pypdfium2
- AI-powered OCR extraction
- Hybrid page-level extraction
- Enhanced extraction with embedded image support
"""

import io
import logging
import os
import tempfile
import time
from typing import List, Optional, Tuple

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from pdf2image import convert_from_path
from PIL import Image

from config import EMBEDDED_IMAGE_COUNT
from services.ai import extract_with_ai
from utils import (
    calculate_native_extraction_accuracy,
    cleanup_file,
)


class PDFExtractor:
    """Service class for PDF text extraction.
    
    Provides multiple extraction strategies for PDF documents:
    - Native text extraction using pypdfium2
    - AI-powered OCR extraction
    - Hybrid page-level extraction
    - Enhanced extraction with embedded image support
    """
    
    def extract_native(self, pdf_path: str) -> Tuple[str, float, float]:
        """Extract text from PDF using pypdfium2 with accuracy scoring.
        
        Uses pypdfium2's native text extraction capabilities to extract
        text from all pages of a PDF document.
        
        Args:
            pdf_path: Path to the PDF file to process.
            
        Returns:
            Tuple[str, float, float]: A tuple containing:
                - Extracted text (str)
                - Processing time in seconds (float)
                - Accuracy score (0.0-100.0) (float)
                
        Note:
            This method works best for PDFs with selectable text.
            Scanned PDFs may return empty or minimal text.
        """
        start_time = time.time()
        
        document = None
        try:
            document = pdfium.PdfDocument(pdf_path)
            all_text: List[str] = []
            
            for i in range(len(document)):
                page = document.get_page(i)
                textpage = page.get_textpage()
                text = textpage.get_text_range()
                
                if text and text.strip():
                    all_text.append(text)
            
            result = "\n".join(all_text)
            elapsed_time = time.time() - start_time
            
            accuracy = calculate_native_extraction_accuracy(result)
            
            return result, elapsed_time, float(accuracy)
        except Exception as e:
            logging.error(f"Error in native PDF extraction: {str(e)}")
            return "", 0.0, 0.0
        finally:
            if document:
                try:
                    document.close()
                except Exception:
                    pass
    
    def extract_ai(self, pdf_path: str) -> Tuple[str, float, float]:
        """Extract text from PDF using AI OCR with accuracy scoring.
        
        Converts PDF pages to images and processes each page using AI OCR.
        Useful for scanned PDFs or PDFs with non-selectable text.
        
        Args:
            pdf_path: Path to the PDF file to process.
            
        Returns:
            Tuple[str, float, float]: A tuple containing:
                - Extracted text (str)
                - Processing time in seconds (float)
                - Average confidence score (0.0-100.0) (float)
                
        Note:
            Requires pdf2image and poppler to be installed.
            Processing time increases with number of pages.
        """
        start_time = time.time()
        
        try:
            pages = convert_from_path(pdf_path, dpi=150)
        except Exception as e:
            logging.error(f"Error converting PDF to images: {str(e)}")
            return "", 0.0, 0.0
        
        all_text: List[str] = []
        all_confidences: List[float] = []
        
        for i, page in enumerate(pages, start=1):
            temp_file = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
            temp_file_path = temp_file.name
            temp_file.close()
            
            try:
                page.save(temp_file_path, "PNG")
                page_text, confidence = extract_with_ai(temp_file_path)
                
                if page_text and not page_text.startswith("[Error"):
                    all_text.append(page_text)
                    all_confidences.append(float(confidence))
                else:
                    logging.warning(f"Page {i} extraction failed or returned error")
                    all_text.append(f"[Page {i} - Extraction failed]")
                    all_confidences.append(0.0)
                    
            except Exception as e:
                logging.error(f"Error processing page {i}: {str(e)}")
                logging.warning(f"Error processing page {i}: {e}")
                all_text.append(f"[Page {i} - Processing error]")
                all_confidences.append(0.0)
            finally:
                cleanup_file(temp_file_path)
        
        result = "\n".join(all_text)
        elapsed_time = time.time() - start_time
        
        avg_accuracy = (
            sum(all_confidences) / len(all_confidences)
            if all_confidences else 0.0
        )
        
        return result, elapsed_time, float(avg_accuracy)
    
    def extract_page_level_hybrid(
        self,
        pdf_path: str
    ) -> Tuple[str, float, int, int, float]:
        """Page-level hybrid processing with accuracy tracking.
        
        Processes each PDF page individually, using native extraction for
        pages with sufficient text, and AI OCR for image-based pages.
        Calculates weighted accuracy based on extraction method used.
        
        Args:
            pdf_path: Path to the PDF file to process.
            
        Returns:
            Tuple[str, float, int, int, float]: A tuple containing:
                - Extracted text (str)
                - Processing time in seconds (float)
                - Number of native pages processed (int)
                - Number of AI pages processed (int)
                - Weighted accuracy score (0.0-100.0) (float)
        """
        start_time = time.time()
        
        document = None
        try:
            document = pdfium.PdfDocument(pdf_path)
            all_text: List[str] = []
            native_page_count = 0
            ai_page_count = 0
            native_chars = 0
            ai_confidences: List[float] = []
            
            for page_num in range(len(document)):
                page = document.get_page(page_num)
                textpage = page.get_textpage()
                text = textpage.get_text_range()
                text = text.strip() if text else ""
                
                if len(text) > 50:
                    all_text.append(text)
                    native_page_count += 1
                    native_chars += len(text)
                else:
                    # Use pdf2image to convert page to image for AI OCR
                    try:
                        # Convert specific page to image
                        page_images = convert_from_path(
                            pdf_path,
                            dpi=150,
                            first_page=page_num + 1,
                            last_page=page_num + 1
                        )
                        
                        if page_images:
                            temp_file = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
                            temp_file_path = temp_file.name
                            temp_file.close()
                            
                            try:
                                page_images[0].save(temp_file_path, "PNG")
                                if (os.path.exists(temp_file_path) and
                                        os.path.getsize(temp_file_path) > 0):
                                    page_text, confidence = extract_with_ai(temp_file_path)
                                    all_text.append(page_text)
                                    ai_page_count += 1
                                    ai_confidences.append(float(confidence))
                                else:
                                    all_text.append(f"[Page {page_num+1} - Extraction failed]")
                                    ai_confidences.append(0.0)
                            finally:
                                cleanup_file(temp_file_path)
                        else:
                            all_text.append(f"[Page {page_num+1} - Extraction failed]")
                            ai_confidences.append(0.0)
                    except Exception as e:
                        logging.error(
                            f"Error processing page {page_num + 1} with AI: {str(e)}"
                        )
                        all_text.append(f"[Page {page_num+1} - Extraction failed]")
                        ai_confidences.append(0.0)
            
            result = "\n".join(all_text)
            elapsed_time = time.time() - start_time
            
            total_chars = len(result)
            if total_chars > 0:
                native_weight = native_chars / total_chars
                ai_weight = 1 - native_weight
                
                native_text_parts = [
                    t for i, t in enumerate(all_text)
                    if i < native_page_count
                ]
                native_accuracy = calculate_native_extraction_accuracy(
                    "\n".join(native_text_parts)
                )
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
            
            return (
                result,
                elapsed_time,
                native_page_count,
                ai_page_count,
                float(weighted_accuracy)
            )
        except Exception as e:
            logging.error(f"Error in hybrid PDF extraction: {str(e)}")
            return "", 0.0, 0, 0, 0.0
        finally:
            if document:
                try:
                    document.close()
                except Exception:
                    pass
    
    def extract_embedded_image(
        self,
        pdf_path: str,
        page_num: int,
        img_index: int,
        pdf_image,
        embedded_images_save_dir: Optional[str] = None,
        source_stem: Optional[str] = None,
    ) -> Tuple[Optional[str], float]:
        """Extract and process a single embedded image with confidence.
        
        Extracts an embedded image from a PDF page and processes it
        using AI OCR to extract text.
        
        Args:
            pdf_path: Path to the PDF file.
            page_num: Page number (1-indexed) for logging.
            img_index: Image index on the page (1-indexed) for logging.
            pdf_image: pypdfium2 PdfImage object from page.get_objects().
            embedded_images_save_dir: If set, PNG is written here and used for OCR (no temp file).
            source_stem: Base name for saved file (without extension); defaults from pdf_path.
            
        Returns:
            Tuple[Optional[str], float]: A tuple containing:
                - Extracted text (str) or None if extraction failed
                - Confidence score (0.0-100.0) (float)
        """
        temp_file_path: Optional[str] = None
        path_for_ai: Optional[str] = None
        
        try:
            # Extract image bitmap from pypdfium2 PdfImage object
            try:
                # Use render=True to actually render the image bitmap
                # This applies transform matrices and alpha masks for better quality
                bitmap = pdf_image.get_bitmap(render=True, scale_to_original=True)
                
                # Convert bitmap to PIL Image
                pil_image = bitmap.to_pil()
                
                # Convert to RGB if necessary (handles different color spaces)
                if pil_image.mode not in ('RGB', 'RGBA', 'L', 'P'):
                    pil_image = pil_image.convert('RGB')
                elif pil_image.mode == 'RGBA':
                    # Create white background for RGBA images
                    background = Image.new('RGB', pil_image.size, (255, 255, 255))
                    background.paste(pil_image, mask=pil_image.split()[3] if len(pil_image.split()) == 4 else None)
                    pil_image = background
                elif pil_image.mode == 'P':
                    pil_image = pil_image.convert('RGB')
                
                stem = (
                    source_stem
                    if source_stem is not None
                    else os.path.splitext(os.path.basename(pdf_path))[0]
                )
                
                if embedded_images_save_dir:
                    os.makedirs(embedded_images_save_dir, exist_ok=True)
                    dest_name = f"{stem}_page{page_num}_img{img_index}.png"
                    path_for_ai = os.path.join(embedded_images_save_dir, dest_name)
                    pil_image.save(path_for_ai, "PNG")
                else:
                    temp_file = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
                    temp_file_path = temp_file.name
                    temp_file.close()
                    pil_image.save(temp_file_path, "PNG")
                    path_for_ai = temp_file_path
                
                if (path_for_ai and os.path.exists(path_for_ai) and
                        os.path.getsize(path_for_ai) > 0):
                    image_text, confidence = extract_with_ai(path_for_ai)
                    if image_text and image_text.strip():
                        logging.debug(
                            f"Extracted {len(image_text)} characters from embedded image "
                            f"on page {page_num}, image {img_index} (confidence: {confidence:.1f}%)"
                        )
                        return (
                            f"--- Page {page_num} Image {img_index} ---\n{image_text}",
                            float(confidence)
                        )
                    else:
                        logging.warning(
                            f"AI OCR returned empty text for embedded image "
                            f"on page {page_num}, image {img_index}"
                        )
                        return None, 0.0
                
                logging.warning(
                    f"Failed to save image file for page {page_num}, image {img_index}"
                )
                return None, 0.0
                
            except Exception as img_error:
                logging.error(
                    f"Error processing image from page {page_num}, "
                    f"image {img_index}: {str(img_error)}"
                )
                return None, 0.0
            
        except Exception as e:
            logging.error(
                f"Error extracting embedded image from page {page_num}, "
                f"image {img_index}: {str(e)}"
            )
            return (
                f"--- Page {page_num} Image {img_index} [Extraction failed] ---",
                0.0
            )
        finally:
            if temp_file_path and os.path.exists(temp_file_path):
                cleanup_file(temp_file_path)
    
    def extract_page_level_hybrid_enhanced(
        self,
        pdf_path: str,
        embedded_images_save_dir: Optional[str] = None,
    ) -> Tuple[str, float, int, int, int, float]:
        """Enhanced page-level hybrid that handles embedded images with accuracy.
        
        Processes PDF pages using hybrid approach (native + AI) and also
        extracts text from embedded images within pages. Provides comprehensive
        extraction for complex PDFs with mixed content.
        
        Args:
            pdf_path: Path to the PDF file to process.
            embedded_images_save_dir: Optional directory to persist per-object PNGs for OCR.
            
        Returns:
            Tuple[str, float, int, int, int, float]: A tuple containing:
                - Extracted text (str)
                - Processing time in seconds (float)
                - Number of native pages processed (int)
                - Number of AI pages processed (int)
                - Total number of images extracted (int)
                - Weighted accuracy score (0.0-100.0) (float)
        """
        start_time = time.time()
        source_stem = os.path.splitext(os.path.basename(pdf_path))[0]
        
        document = None
        try:
            document = pdfium.PdfDocument(pdf_path)
            all_content: List[str] = []
            native_page_count = 0
            ai_page_count = 0
            total_images_extracted = 0
            
            native_chars = 0
            ai_confidences: List[float] = []
            
            for page_num in range(len(document)):
                page = document.get_page(page_num)
                page_content: List[str] = []
                
                textpage = page.get_textpage()
                text = textpage.get_text_range()
                text = text.strip() if text else ""
                
                if len(text) > 50:
                    page_content.append(text)
                    native_page_count += 1
                    native_chars += len(text)
                    
                    # Extract embedded images from pages with text
                    # Filter objects to get only image objects
                    try:
                        image_objects = list(page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE]))
                        if image_objects:
                            logging.info(f"Found {len(image_objects)} embedded image(s) on page {page_num + 1}")
                    except Exception as obj_error:
                        logging.warning(f"Error getting objects from page {page_num + 1}: {str(obj_error)}")
                        image_objects = []
                    
                    if image_objects:
                        limit = EMBEDDED_IMAGE_COUNT
                        n_on_page = len(image_objects)
                        images_to_process = image_objects[:limit]
                        if n_on_page > limit:
                            logging.info(
                                f"Processing {limit} of {n_on_page} embedded images on page {page_num + 1} "
                                f"(EMBEDDED_IMAGE_COUNT={limit})"
                            )
                        for img_index, pdf_image in enumerate(images_to_process):
                            display_index = img_index + 1
                            try:
                                # The filtered objects are already PdfImage instances
                                logging.info(
                                    f"Extracting embedded image {display_index} from page {page_num + 1}"
                                )
                                image_text, confidence = self.extract_embedded_image(
                                    pdf_path,
                                    page_num + 1,
                                    display_index,
                                    pdf_image,
                                    embedded_images_save_dir=embedded_images_save_dir,
                                    source_stem=source_stem,
                                )
                                if image_text:
                                    page_content.append(image_text)
                                    ai_confidences.append(float(confidence))
                                    total_images_extracted += 1
                                    logging.info(
                                        f"Successfully extracted embedded image {display_index} from page {page_num + 1} "
                                        f"(confidence: {confidence:.1f}%)"
                                    )
                                else:
                                    logging.warning(
                                        f"Embedded image {display_index} from page {page_num + 1} returned no text"
                                    )
                            except Exception as img_error:
                                logging.error(
                                    f"Error extracting embedded image {display_index} from page {page_num + 1}: {str(img_error)}",
                                    exc_info=True
                                )
                                
                else:
                    # Use AI OCR for image-based pages
                    try:
                        # Convert specific page to image
                        page_images = convert_from_path(
                            pdf_path,
                            dpi=150,
                            first_page=page_num + 1,
                            last_page=page_num + 1
                        )
                        
                        if page_images:
                            temp_file = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
                            temp_file_path = temp_file.name
                            temp_file.close()
                            
                            try:
                                page_images[0].save(temp_file_path, "PNG")
                                if (os.path.exists(temp_file_path) and
                                        os.path.getsize(temp_file_path) > 0):
                                    page_text, confidence = extract_with_ai(temp_file_path)
                                    page_content.append(page_text)
                                    ai_page_count += 1
                                    ai_confidences.append(float(confidence))
                                else:
                                    page_content.append(f"[Page {page_num+1} - Extraction failed]")
                                    ai_confidences.append(0.0)
                            finally:
                                cleanup_file(temp_file_path)
                        else:
                            page_content.append(f"[Page {page_num+1} - Extraction failed]")
                            ai_confidences.append(0.0)
                    except Exception as e:
                        logging.error(
                            f"Error processing page {page_num + 1} with AI: {str(e)}"
                        )
                        page_content.append(f"[Page {page_num+1} - Extraction failed]")
                        ai_confidences.append(0.0)
                
                if page_content:
                    all_content.extend(page_content)
            
            result = "\n".join(all_content)
            elapsed_time = time.time() - start_time
            
            total_chars = len(result)
            if total_chars > 0:
                native_weight = native_chars / total_chars
                ai_weight = 1 - native_weight
                
                native_accuracy = (
                    calculate_native_extraction_accuracy(result[:native_chars])
                    if native_chars > 0 else 0.0
                )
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
            
            # Log summary of extraction
            logging.info(
                f"Enhanced hybrid extraction completed: "
                f"{native_page_count} native pages, {ai_page_count} AI pages, "
                f"{total_images_extracted} embedded images extracted, "
                f"accuracy: {weighted_accuracy:.1f}%"
            )
            
            return (
                result,
                elapsed_time,
                native_page_count,
                ai_page_count,
                total_images_extracted,
                float(weighted_accuracy)
            )
        except Exception as e:
            logging.error(f"Error in enhanced hybrid PDF extraction: {str(e)}")
            return "", 0.0, 0, 0, 0, 0.0
        finally:
            if document:
                try:
                    document.close()
                except Exception:
                    pass


# ============================================================================
# Global singleton instance for backward compatibility
# ============================================================================

_pdf_extractor = PDFExtractor()


# ============================================================================
# Function-based API for backward compatibility
# ============================================================================

def extract_pdf_native(pdf_path: str) -> Tuple[str, float, float]:
    """Extract text from PDF using pypdfium2 with accuracy scoring.
    
    Backward compatibility function that delegates to PDFExtractor.
    
    Args:
        pdf_path: Path to the PDF file to process.
        
    Returns:
        Tuple[str, float, float]: (extracted_text, elapsed_time, accuracy) tuple.
    """
    return _pdf_extractor.extract_native(pdf_path)


def extract_pdf_ai(pdf_path: str) -> Tuple[str, float, float]:
    """Extract text from PDF using AI OCR with accuracy scoring.
    
    Backward compatibility function that delegates to PDFExtractor.
    
    Args:
        pdf_path: Path to the PDF file to process.
        
    Returns:
        Tuple[str, float, float]: (extracted_text, elapsed_time, accuracy) tuple.
    """
    return _pdf_extractor.extract_ai(pdf_path)


def extract_pdf_page_level_hybrid(
    pdf_path: str
) -> Tuple[str, float, int, int, float]:
    """Page-level hybrid processing with accuracy tracking.
    
    Backward compatibility function that delegates to PDFExtractor.
    
    Args:
        pdf_path: Path to the PDF file to process.
        
    Returns:
        Tuple[str, float, int, int, float]: (text, time, native_pages, ai_pages, accuracy) tuple.
    """
    return _pdf_extractor.extract_page_level_hybrid(pdf_path)


def extract_embedded_image(
    pdf_path: str,
    page_num: int,
    img_index: int,
    pdf_image,
    embedded_images_save_dir: Optional[str] = None,
    source_stem: Optional[str] = None,
) -> Tuple[Optional[str], float]:
    """Extract and process a single embedded image with confidence.
    
    Backward compatibility function that delegates to PDFExtractor.
    
    Args:
        pdf_path: Path to the PDF file.
        page_num: Page number (1-indexed) for logging.
        img_index: Image index on the page (1-indexed) for logging.
        pdf_image: pypdfium2 PdfImage object from page.get_objects().
        
    Returns:
        Tuple[Optional[str], float]: (image_text, confidence) tuple.
    """
    return _pdf_extractor.extract_embedded_image(
        pdf_path,
        page_num,
        img_index,
        pdf_image,
        embedded_images_save_dir=embedded_images_save_dir,
        source_stem=source_stem,
    )


def extract_pdf_page_level_hybrid_enhanced(
    pdf_path: str,
    embedded_images_save_dir: Optional[str] = None,
) -> Tuple[str, float, int, int, int, float]:
    """Enhanced page-level hybrid that handles embedded images with accuracy.
    
    Backward compatibility function that delegates to PDFExtractor.
    
    Args:
        pdf_path: Path to the PDF file to process.
        
    Returns:
        Tuple[str, float, int, int, int, float]: (text, time, native_pages, ai_pages, images, accuracy) tuple.
    """
    return _pdf_extractor.extract_page_level_hybrid_enhanced(
        pdf_path,
        embedded_images_save_dir=embedded_images_save_dir,
    )
