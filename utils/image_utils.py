"""Image compression and processing utilities.

This module provides functions for compressing images to reduce file size
for API processing, with support for both standard and aggressive compression.
"""

import logging
import os
import time
from typing import Optional

from PIL import Image


class ImageUtils:
    """Utility class for image compression and processing.
    
    Provides methods for compressing images to reduce file size for API
    processing, with support for both standard and aggressive compression.
    """
    
    @staticmethod
    def compress_image(
        image_path: str,
        max_size_mb: float = 5,
        quality: int = 85
    ) -> str:
        """Compress image to reduce file size for API processing.
        
        Compresses an image file to meet a maximum size requirement by:
        1. Converting RGBA/LA/P mode images to RGB
        2. Resizing if dimensions exceed 3000px
        3. Reducing JPEG quality progressively
        4. Resizing further if needed
        
        Args:
            image_path: Path to the image file to compress.
            max_size_mb: Maximum file size in megabytes (default: 5).
            quality: Initial JPEG quality (default: 85, reduced if needed).
            
        Returns:
            str: Path to the compressed image file. Returns original path
                 if compression is not needed or fails. Returns new path
                 for compressed file.
                 
        Note:
            Creates a new compressed file with a timestamp suffix to avoid
            overwriting the original. The original file is not modified.
        """
        try:
            img = Image.open(image_path)
            
            # Handle multi-page TIFF - use first page only for compression
            file_ext = os.path.splitext(image_path)[1].lower().lstrip('.')
            if file_ext in ['tif', 'tiff']:
                try:
                    img.seek(0)  # Ensure we're on first page
                except Exception:
                    pass  # If seek fails, continue with current page
            
            # Handle multi-frame GIF - use first frame only for compression
            if file_ext == 'gif':
                try:
                    img.seek(0)  # Ensure we're on first frame
                except Exception:
                    pass  # If seek fails, continue with current frame
            
            if img.mode in ('RGBA', 'LA', 'P'):
                background = Image.new('RGB', img.size, (255, 255, 255))
                if img.mode == 'P':
                    img = img.convert('RGBA')
                background.paste(img, mask=img.split()[-1] if img.mode == 'RGBA' else None)
                img = background
            
            original_size = os.path.getsize(image_path) / (1024 * 1024)
            
            if original_size <= max_size_mb:
                return image_path
            
            max_dimension = 3000
            if max(img.size) > max_dimension:
                ratio = max_dimension / max(img.size)
                new_size = tuple(int(dim * ratio) for dim in img.size)
                img = img.resize(new_size, Image.Resampling.LANCZOS)
                logging.info(f"Resized image from {img.size} to {new_size}")
            
            # Create compressed path with unique name to avoid conflicts
            base_name = os.path.splitext(image_path)[0]
            compressed_path = f"{base_name}_compressed_{int(time.time())}.jpg"
            
            current_quality = quality
            while current_quality > 20:
                img.save(compressed_path, 'JPEG', quality=current_quality, optimize=True)
                compressed_size = os.path.getsize(compressed_path) / (1024 * 1024)
                
                if compressed_size <= max_size_mb:
                    logging.info(f"Compressed image from {original_size:.2f}MB to {compressed_size:.2f}MB (quality={current_quality})")
                    return compressed_path
                
                current_quality -= 10
            
            ratio = 0.8
            while ratio > 0.3:
                new_size = tuple(int(dim * ratio) for dim in img.size)
                img_resized = img.resize(new_size, Image.Resampling.LANCZOS)
                img_resized.save(compressed_path, 'JPEG', quality=60, optimize=True)
                compressed_size = os.path.getsize(compressed_path) / (1024 * 1024)
                
                if compressed_size <= max_size_mb:
                    logging.info(f"Resized and compressed image to {compressed_size:.2f}MB")
                    return compressed_path
                
                ratio -= 0.1
            
            logging.warning(f"Could not compress image below {max_size_mb}MB threshold")
            return compressed_path
            
        except Exception as e:
            logging.error(f"Error compressing image: {str(e)}")
            return image_path
    
    @staticmethod
    def compress_image_aggressive(
        image_path: str,
        max_dimension: int = 1500,
        quality: int = 50
    ) -> str:
        """Aggressively compress image for token limit issues.
        
        Performs aggressive compression to minimize token count when processing
        images through vision models. Reduces both dimensions and quality
        significantly more than standard compression.
        
        Args:
            image_path: Path to the image file to compress.
            max_dimension: Maximum dimension (width or height) in pixels (default: 1500).
            quality: JPEG quality for aggressive compression (default: 50).
            
        Returns:
            str: Path to the aggressively compressed image file. Returns original
                 path if compression fails.
                 
        Note:
            Creates a new compressed file with "_aggressive_" suffix and timestamp
            to avoid overwriting the original. Used specifically for handling
            token limit errors in vision model processing.
        """
        try:
            img = Image.open(image_path)
            original_size_info = img.size
            
            # Handle multi-page TIFF - use first page only for compression
            file_ext = os.path.splitext(image_path)[1].lower().lstrip('.')
            if file_ext in ['tif', 'tiff']:
                try:
                    img.seek(0)  # Ensure we're on first page
                except Exception:
                    pass  # If seek fails, continue with current page
            
            # Handle multi-frame GIF - use first frame only for compression
            if file_ext == 'gif':
                try:
                    img.seek(0)  # Ensure we're on first frame
                except Exception:
                    pass  # If seek fails, continue with current frame
            
            if img.mode in ('RGBA', 'LA', 'P'):
                background = Image.new('RGB', img.size, (255, 255, 255))
                if img.mode == 'P':
                    img = img.convert('RGBA')
                background.paste(img, mask=img.split()[-1] if img.mode == 'RGBA' else None)
                img = background
            
            # Aggressively resize to reduce token count
            if max(img.size) > max_dimension:
                ratio = max_dimension / max(img.size)
                new_size = tuple(int(dim * ratio) for dim in img.size)
                img = img.resize(new_size, Image.Resampling.LANCZOS)
                logging.info(f"Aggressively resized image from {original_size_info} to {new_size} for token limit")
            else:
                new_size = img.size
            
            # Create compressed path with unique name to avoid conflicts
            base_name = os.path.splitext(image_path)[0]
            compressed_path = f"{base_name}_aggressive_{int(time.time())}.jpg"
            
            img.save(compressed_path, 'JPEG', quality=quality, optimize=True)
            
            compressed_size = os.path.getsize(compressed_path) / (1024 * 1024)
            logging.info(f"Aggressively compressed image to {compressed_size:.2f}MB (dimension: {max(new_size)}, quality: {quality})")
            
            return compressed_path
            
        except Exception as e:
            logging.error(f"Error in aggressive image compression: {str(e)}")
            return image_path


# ============================================================================
# Global singleton instance for backward compatibility
# ============================================================================

_image_utils = ImageUtils()


# ============================================================================
# Function-based API for backward compatibility
# ============================================================================

def compress_image(
    image_path: str,
    max_size_mb: float = 5,
    quality: int = 85
) -> str:
    """Compress image to reduce file size for API processing.
    
    Backward compatibility function that delegates to ImageUtils.
    
    Args:
        image_path: Path to the image file to compress.
        max_size_mb: Maximum file size in megabytes (default: 5).
        quality: Initial JPEG quality (default: 85, reduced if needed).
        
    Returns:
        str: Path to the compressed image file.
    """
    return _image_utils.compress_image(image_path, max_size_mb, quality)


def compress_image_aggressive(
    image_path: str,
    max_dimension: int = 1500,
    quality: int = 50
) -> str:
    """Aggressively compress image for token limit issues.
    
    Backward compatibility function that delegates to ImageUtils.
    
    Args:
        image_path: Path to the image file to compress.
        max_dimension: Maximum dimension in pixels (default: 1500).
        quality: JPEG quality for aggressive compression (default: 50).
        
    Returns:
        str: Path to the aggressively compressed image file.
    """
    return _image_utils.compress_image_aggressive(image_path, max_dimension, quality)
