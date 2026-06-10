"""Token counting and text chunking utilities.

This module provides functions for accurate token counting using tiktoken
and intelligent text chunking that preserves sentence boundaries.
"""

import logging
import re
from typing import Any, Dict, List

from config import DYNAMIC_EXTRACTED_TEXT_LIMIT, get_token_encoding


class TokenUtils:
    """Utility class for token counting and text chunking.
    
    Provides methods for accurate token counting using tiktoken and
    intelligent text chunking that preserves sentence boundaries.
    """
    
    @staticmethod
    def estimate_token_count(text: str) -> int:
        """Count tokens in text using tiktoken library for accurate token estimation.
        
        Uses the encoding appropriate for the configured model. Falls back to
        character-based estimation if tiktoken encoding fails.
        
        Args:
            text: Text to count tokens for.
            
        Returns:
            int: Number of tokens in the text. Returns 0 for empty text.
            
        Note:
            Uses a conservative fallback estimate of 3 characters per token
            if tiktoken encoding is unavailable.
        """
        if not text:
            return 0
        
        try:
            encoding = get_token_encoding()
            # Count tokens using tiktoken
            tokens = encoding.encode(text)
            return len(tokens)
        except Exception as e:
            # Fallback to character-based estimation if tiktoken fails
            logging.warning(
                f"Error counting tokens with tiktoken: {str(e)}. "
                "Using fallback estimation."
            )
            # Conservative fallback: 3 characters per token
            return len(text) // 3
    
    @staticmethod
    def split_text_into_chunks(text: str, max_tokens_per_chunk: int) -> List[str]:
        """Split text into chunks based on token limit using accurate token counting.
        
        Intelligently splits text at sentence and paragraph boundaries to preserve
        context. Uses tiktoken for accurate token counting. Falls back to
        character-based splitting if encoding is unavailable.
        
        Args:
            text: Text to split into chunks.
            max_tokens_per_chunk: Maximum number of tokens allowed per chunk.
            
        Returns:
            List[str]: List of text chunks, each within the token limit.
                      Returns empty list for empty input, single-item list
                      if text fits in one chunk.
                      
        Note:
            The function attempts to split at paragraph boundaries first,
            then at sentence boundaries, to maintain readability and context.
            As a last resort, it may split by character count if a chunk
            still exceeds the limit after sentence-level splitting.
        """
        if not text or not text.strip():
            return []
        
        # Get accurate token count using tiktoken
        total_tokens = TokenUtils.estimate_token_count(text)
        
        # If text fits in one chunk, return as is
        if total_tokens <= max_tokens_per_chunk:
            return [text]
        
        try:
            encoding = get_token_encoding()
        except Exception as e:
            # Fallback to character-based splitting if encoding fails
            logging.warning(
                f"Could not get encoding for chunking: {str(e)}. "
                "Using character-based fallback."
            )
            chars_per_chunk = max_tokens_per_chunk * 3  # Fallback estimate
            return [
                text[i:i + chars_per_chunk]
                for i in range(0, len(text), chars_per_chunk)
            ]
        
        chunks = []
        current_chunk = ""
        current_chunk_tokens = 0
        
        # Split by paragraphs first (double newline)
        paragraphs = text.split('\n\n')
        
        for para in paragraphs:
            para_tokens = TokenUtils.estimate_token_count(para)
            
            # If paragraph itself is too large, split by sentences
            if para_tokens > max_tokens_per_chunk:
                sentences = re.split(r'([.!?]+\s+)', para)
                sentence_pairs = []
                for i in range(0, len(sentences) - 1, 2):
                    if i + 1 < len(sentences):
                        sentence_pairs.append(sentences[i] + sentences[i + 1])
                    else:
                        sentence_pairs.append(sentences[i])
                
                for sentence in sentence_pairs:
                    sent_tokens = TokenUtils.estimate_token_count(sentence)
                    
                    if current_chunk_tokens + sent_tokens <= max_tokens_per_chunk:
                        current_chunk += sentence
                        current_chunk_tokens += sent_tokens
                    else:
                        # Save current chunk and start new one
                        if current_chunk:
                            chunks.append(current_chunk.strip())
                        current_chunk = sentence
                        current_chunk_tokens = sent_tokens
            else:
                # Check if adding this paragraph would exceed limit
                if current_chunk_tokens + para_tokens <= max_tokens_per_chunk:
                    if current_chunk:
                        current_chunk += '\n\n' + para
                    else:
                        current_chunk = para
                    current_chunk_tokens += para_tokens
                else:
                    # Save current chunk and start new one
                    if current_chunk:
                        chunks.append(current_chunk.strip())
                    current_chunk = para
                    current_chunk_tokens = para_tokens
        
        # Add remaining chunk
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        # Final validation: ensure all chunks are within token limit
        # If any chunk is still too large, split it further
        validated_chunks = []
        for chunk in chunks:
            chunk_tokens = TokenUtils.estimate_token_count(chunk)
            if chunk_tokens <= max_tokens_per_chunk:
                validated_chunks.append(chunk)
            else:
                # Split this chunk by character count as last resort
                # This should rarely happen if token counting is accurate
                logging.warning(f"Chunk still too large ({chunk_tokens} tokens). Splitting further.")
                chars_per_chunk = int((max_tokens_per_chunk / chunk_tokens) * len(chunk))
                sub_chunks = [chunk[i:i + chars_per_chunk] for i in range(0, len(chunk), chars_per_chunk)]
                validated_chunks.extend(sub_chunks)
        
        return validated_chunks if validated_chunks else [text]
    
    @staticmethod
    def merge_extraction_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Merge multiple extraction results from chunks into a single result.
        
        Combines extraction results from multiple text chunks, handling conflicts
        intelligently:
        - Prefers non-null values over null values
        - For multiple non-null values, uses the last one (from later chunks)
        - For list/array values, combines all lists into one
        - Returns empty dict if input is empty
        
        Args:
            results: List of dictionaries from chunk extractions. Each dictionary
                     contains key-value pairs extracted from a text chunk.
            
        Returns:
            Dict[str, Any]: Merged dictionary containing all unique keys with
                           combined or resolved values. Returns empty dict if
                           input list is empty.
        """
        if not results:
            return {}
        
        if len(results) == 1:
            return results[0]
        
        merged = {}
        
        # Collect all keys from all results
        all_keys = set()
        for result in results:
            if isinstance(result, dict):
                all_keys.update(result.keys())
        
        # Merge values for each key
        for key in all_keys:
            values = []
            for result in results:
                if isinstance(result, dict) and key in result:
                    value = result[key]
                    if value is not None:
                        values.append(value)
            
            if not values:
                merged[key] = None
            elif len(values) == 1:
                merged[key] = values[0]
            else:
                # Multiple non-null values - prefer later ones, or merge if lists
                # For lists/arrays, combine them
                if isinstance(values[-1], list):
                    combined_list = []
                    for v in values:
                        if isinstance(v, list):
                            combined_list.extend(v)
                        else:
                            combined_list.append(v)
                    merged[key] = combined_list
                else:
                    # For other types, use the last non-null value
                    merged[key] = values[-1]
        
        return merged


# ============================================================================
# Global singleton instance for backward compatibility
# ============================================================================

_token_utils = TokenUtils()


# ============================================================================
# Function-based API for backward compatibility
# ============================================================================

def estimate_token_count(text: str) -> int:
    """Count tokens in text using tiktoken library for accurate token estimation.
    
    Backward compatibility function that delegates to TokenUtils.
    
    Args:
        text: Text to count tokens for.
        
    Returns:
        int: Number of tokens in the text.
    """
    return _token_utils.estimate_token_count(text)


def split_text_into_chunks(text: str, max_tokens_per_chunk: int) -> List[str]:
    """Split text into chunks based on token limit using accurate token counting.
    
    Backward compatibility function that delegates to TokenUtils.
    
    Args:
        text: Text to split into chunks.
        max_tokens_per_chunk: Maximum number of tokens allowed per chunk.
        
    Returns:
        List[str]: List of text chunks.
    """
    return _token_utils.split_text_into_chunks(text, max_tokens_per_chunk)


def merge_extraction_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge multiple extraction results from chunks into a single result.
    
    Backward compatibility function that delegates to TokenUtils.
    
    Args:
        results: List of dictionaries from chunk extractions.
        
    Returns:
        Dict[str, Any]: Merged dictionary.
    """
    return _token_utils.merge_extraction_results(results)
