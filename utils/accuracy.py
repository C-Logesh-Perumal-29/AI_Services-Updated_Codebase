"""Accuracy calculation functions.

This module provides functions for calculating and parsing accuracy scores
for text extraction operations, both for native extraction and AI-based OCR.
"""

import json
import logging
import re
from typing import Tuple


class AccuracyCalculator:
    """Utility class for accuracy calculation and parsing.
    
    Provides methods for calculating accuracy scores for native extraction
    and parsing confidence scores from AI responses.
    """
    
    @staticmethod
    def calculate_native_extraction_accuracy(extracted_text: str) -> float:
        """Calculate accuracy score for native text extraction.
        
        Computes an accuracy score based on multiple factors:
        - Structure score (30%): Ratio of non-empty lines
        - Encoding score (25%): Ratio of printable characters
        - Word quality score (25%): Ratio of valid word lengths
        - Completeness score (20%): Sentence structure completeness
        
        Args:
            extracted_text: The extracted text to evaluate.
            
        Returns:
            float: Accuracy score between 80.0 and 100.0. Returns 0.0
                   for empty text.
        """
        if not extracted_text or not extracted_text.strip():
            return 0.0
        
        accuracy_scores = []
        
        lines = extracted_text.split('\n')
        non_empty_lines = [line for line in lines if line.strip()]
        if len(lines) > 0:
            structure_score = (len(non_empty_lines) / len(lines)) * 100
            accuracy_scores.append(structure_score * 0.30)
        
        valid_chars = sum(1 for c in extracted_text if c.isprintable() or c.isspace())
        total_chars = len(extracted_text)
        if total_chars > 0:
            encoding_score = (valid_chars / total_chars) * 100
            accuracy_scores.append(encoding_score * 0.25)
        
        words = re.findall(r'\b\w+\b', extracted_text)
        if words:
            valid_words = sum(1 for word in words if 2 <= len(word) <= 20)
            word_quality_score = (valid_words / len(words)) * 100
            accuracy_scores.append(word_quality_score * 0.25)
        
        sentences = re.findall(r'[.!?]+', extracted_text)
        if len(words) > 0:
            sentence_ratio = len(sentences) / (len(words) / 15)
            completeness_score = min(100, sentence_ratio * 100)
            accuracy_scores.append(completeness_score * 0.20)
        
        final_accuracy = sum(accuracy_scores) if accuracy_scores else 85.0
        
        return max(80.0, min(100.0, final_accuracy))
    
    @staticmethod
    def parse_ai_response_with_confidence(response_text: str) -> Tuple[str, float]:
        """Parse AI response to extract text and confidence score.
        
        Parses AI OCR responses that may contain confidence scores in various
        formats:
        - JSON format with 'text' and 'confidence' fields
        - Text format with [CONFIDENCE: XX%] marker
        - Plain text (confidence estimated)
        
        Args:
            response_text: The raw response text from the AI model.
            
        Returns:
            Tuple[str, float]: A tuple containing:
                - Extracted text (cleaned of confidence markers)
                - Confidence score (0.0-100.0)
        """
        try:
            if response_text.strip().startswith('{'):
                data = json.loads(response_text)
                text = data.get('text', '')
                confidence = data.get('confidence', 90.0)
                return text, float(confidence)
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            logging.debug(f"Could not parse JSON response: {str(e)}")
            # Continue to try other parsing methods
            pass
        
        confidence_pattern = r'\[CONFIDENCE:\s*(\d+(?:\.\d+)?)\%?\]'
        match = re.search(confidence_pattern, response_text, re.IGNORECASE)
        
        if match:
            confidence = float(match.group(1))
            clean_text = re.sub(confidence_pattern, '', response_text, flags=re.IGNORECASE).strip()
            return clean_text, confidence
        
        estimated_confidence = AccuracyCalculator.estimate_ai_confidence(response_text)
        return response_text, estimated_confidence
    
    @staticmethod
    def estimate_ai_confidence(text: str) -> float:
        """Estimate confidence score when model doesn't provide it explicitly.
        
        Estimates confidence based on heuristics:
        - Text length (longer text = higher confidence)
        - Word quality (valid word length ratio)
        - Special character ratio (fewer special chars = higher confidence)
        
        Args:
            text: The extracted text to evaluate.
            
        Returns:
            float: Estimated confidence score (0.0-100.0). Returns 0.0
                   for empty text, default 85.0 if no indicators available.
        """
        if not text or not text.strip():
            return 0.0
        
        confidence_indicators = []
        
        if len(text) > 100:
            confidence_indicators.append(95.0)
        elif len(text) > 50:
            confidence_indicators.append(85.0)
        elif len(text) > 20:
            confidence_indicators.append(75.0)
        else:
            confidence_indicators.append(60.0)
        
        words = re.findall(r'\b\w+\b', text)
        if words:
            valid_words = sum(1 for word in words if 2 <= len(word) <= 20)
            word_quality = (valid_words / len(words)) * 100
            confidence_indicators.append(word_quality)
        
        special_chars = len(re.findall(r'[^\w\s]', text))
        if len(text) > 0:
            special_ratio = special_chars / len(text)
            special_score = max(0, 100 - (special_ratio * 200))
            confidence_indicators.append(special_score)
        
        return sum(confidence_indicators) / len(confidence_indicators) if confidence_indicators else 85.0


# ============================================================================
# Global singleton instance for backward compatibility
# ============================================================================

_accuracy_calculator = AccuracyCalculator()


# ============================================================================
# Function-based API for backward compatibility
# ============================================================================

def calculate_native_extraction_accuracy(extracted_text: str) -> float:
    """Calculate accuracy score for native text extraction.
    
    Backward compatibility function that delegates to AccuracyCalculator.
    
    Args:
        extracted_text: The extracted text to evaluate.
        
    Returns:
        float: Accuracy score between 80.0 and 100.0.
    """
    return _accuracy_calculator.calculate_native_extraction_accuracy(extracted_text)


def parse_ai_response_with_confidence(response_text: str) -> Tuple[str, float]:
    """Parse AI response to extract text and confidence score.
    
    Backward compatibility function that delegates to AccuracyCalculator.
    
    Args:
        response_text: The raw response text from the AI model.
        
    Returns:
        Tuple[str, float]: (extracted_text, confidence_score) tuple.
    """
    return _accuracy_calculator.parse_ai_response_with_confidence(response_text)


def estimate_ai_confidence(text: str) -> float:
    """Estimate confidence score when model doesn't provide it explicitly.
    
    Backward compatibility function that delegates to AccuracyCalculator.
    
    Args:
        text: The extracted text to evaluate.
        
    Returns:
        float: Estimated confidence score (0.0-100.0).
    """
    return _accuracy_calculator.estimate_ai_confidence(text)
