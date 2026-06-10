"""AI service for OCR and document processing.

This module provides AI-powered text extraction, document type detection,
and structured data extraction using LLM models. Supports image OCR, template-based
extraction, and dynamic key-value pair extraction.
"""

import base64
import json
import logging
import os
import re
import time
from typing import Any, Dict, List, Tuple

from config import (
    BASE_URL,
    DYNAMIC_EXTRACTED_TEXT_LIMIT,
    MODEL,
    MODEL_MAX_TOKENS,
    PROMPT_RESERVE_TOKENS,
    get_openai_client,
)
from services.template import (
    get_available_template_types,
    get_template_description,
    get_template_keys,
    normalize_key,
)
from utils import (
    cleanup_file,
    compress_image,
    compress_image_aggressive,
    estimate_token_count,
    merge_extraction_results,
    parse_ai_response_with_confidence,
    split_text_into_chunks,
)


class AIService:
    """Service for AI-powered text extraction and document processing.
    
    Handles OCR extraction from images, document type detection, and structured
    data extraction using LLM models. Includes retry logic and error handling
    for various failure scenarios.
    
    Attributes:
        client: OpenAI-compatible client instance.
        model: AI model name to use.
        base_url: Base URL for the AI API.
    """
    
    # OCR prompt template
#     OCR_PROMPT = """
# You are an OCR and document figure extraction assistant.
 
# IMPORTANT:
# Each page image referenced below is a real image extracted from the document.
 
# TASK:
# 1. Extract the main document text first.
# 2. After text extraction, describe each image separately.
 

# PART 1: MAIN TEXT EXTRACTION

# RULES:
# 1. Extract ONLY clearly visible and readable text.
# 2. Preserve original line breaks, spacing, numbering, and formatting.
# 3. Do NOT infer, correct, paraphrase, or complete missing text.
# 4. Do NOT explain or summarize content.
# 5. If text is unclear or partially visible, omit it.
 

# PART 2: IMAGE DESCRIPTION

# RULES (STRICT):
# 1. Describe ONLY what is directly visible in the image.
# 2. Do NOT explain meaning, function, or purpose.
# 3. Do NOT interpret diagrams or explain labels.
# 4. Do NOT infer actions, measurements, or outcomes.
# 5. If labels or captions are visible, mention that labels are present without explanation.
# 6. Limit each description to 1 or 2 short sentences.
# 7. If an image contains no readable text, explicitly say:
#    “No visible text within the illustration.”
 

# OUTPUT FORMAT (MANDATORY):

# [CONFIDENCE: XX%]
 
# <MAIN TEXT EXTRACTION>
 
# Page <page_number> Image <image_number>
# <minimal factual description>
 
# Page <page_number> Image <image_number>
# <minimal factual description>
 
# Begin extraction now.
    
# """
    
    # Kabil Sir
    # You are an advanced OCR assistant. Extract ALL visible text from this image, preserving the original layout as closely as possible.

    # LP - OCR Prompt
    # You are an advanced OCR assistant. Extract ALL visible text from this image exactly as it appears
    
    # OCR prompt template
    OCR_PROMPT = """You are an advanced OCR assistant. Extract ALL visible text from this image, preserving the original layout as closely as possible.

INSTRUCTIONS:
1. Extract all printed text, handwritten text, numbers, dates, amounts, and text in any language
2. Preserve line breaks and formatting
3. Include everything you can read with confidence

After extraction, evaluate your confidence in the accuracy of the extraction and provide a confidence score.

OUTPUT FORMAT:
Return your response in this format:
[CONFIDENCE: XX%]
<extracted text here>

Where XX is your confidence percentage (0-100) based on:
- Image clarity and quality
- Text readability
- Completeness of extraction
- Your certainty in character recognition

Now extract the text:"""
    
    def __init__(
        self,
        client=None,
        model: str = MODEL,
        base_url: str = BASE_URL
    ) -> None:
        """Initialize AIService.
        
        Args:
            client: OpenAI-compatible client instance. If None, uses get_openai_client().
            model: AI model name to use.
            base_url: Base URL for the AI API.
        """
        self.client = client if client is not None else get_openai_client()
        self.model = model
        self.base_url = base_url
        self._last_structured_extraction_meta: Dict[str, Any] = {}
        self._last_dynamic_extraction_meta: Dict[str, Any] = {}

    def _normalize_json_text(self, response_text: str) -> str:
        """Normalize model output by removing markdown fences and noise."""
        cleaned = re.sub(r"```json\s*", "", response_text or "", flags=re.IGNORECASE)
        cleaned = re.sub(r"```\s*", "", cleaned)
        return cleaned.strip()

    def _extract_balanced_json_candidate(self, text: str) -> str:
        """Extract first balanced JSON object/array candidate from text."""
        if not text:
            return text
        start = -1
        opener = ""
        for i, ch in enumerate(text):
            if ch in ("{", "["):
                start = i
                opener = ch
                break
        if start < 0:
            return text
        closer = "}" if opener == "{" else "]"
        depth = 0
        in_string = False
        escaped = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
                continue
            if ch == opener:
                depth += 1
            elif ch == closer:
                depth -= 1
                if depth == 0:
                    return text[start:i + 1]
        return text[start:]

    def _repair_json_text(self, text: str) -> str:
        """Apply lightweight, deterministic JSON repairs."""
        repaired = text.strip()
        repaired = re.sub(r",\s*([}\]])", r"\1", repaired)
        return repaired

    def _parse_json_payload(self, response_text: str) -> Tuple[Any, str]:
        """Parse model output into JSON with bounded normalization/repair."""
        normalized = self._normalize_json_text(response_text)
        candidate = self._extract_balanced_json_candidate(normalized)
        try:
            return json.loads(candidate), candidate
        except json.JSONDecodeError:
            repaired = self._repair_json_text(candidate)
            return json.loads(repaired), repaired

    def _compute_chunk_token_limit(
        self,
        prompt_template: str,
        output_tokens: int,
        safety_margin: int = 400,
        minimum_limit: int = 500,
    ) -> int:
        """Compute safe chunk limit based on model context and prompt budget."""
        prompt_tokens = estimate_token_count(prompt_template)
        available = (
            MODEL_MAX_TOKENS
            - PROMPT_RESERVE_TOKENS
            - output_tokens
            - prompt_tokens
            - safety_margin
        )
        return max(minimum_limit, min(DYNAMIC_EXTRACTED_TEXT_LIMIT, available))

    def _invoke_completion_with_retry(
        self,
        prompt_builder,
        initial_chunk_text: str,
        max_tokens: int,
        timeout: int,
        chunk_idx: int,
        total_chunks: int,
        stage: str,
    ) -> Tuple[str, str, bool]:
        """Call model and retry once with reduced chunk if truncated."""
        current_chunk = initial_chunk_text
        for attempt in range(2):
            prompt = prompt_builder(current_chunk)
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=0.1,
                timeout=timeout,
            )
            choice = completion.choices[0]
            response_text = (choice.message.content or "").strip()
            finish_reason = (choice.finish_reason or "").lower()
            if finish_reason != "length" or attempt == 1:
                return response_text, finish_reason, attempt == 1

            # Retry once with a smaller chunk if output was truncated.
            reduced_limit = max(500, int(estimate_token_count(current_chunk) * 0.6))
            smaller_chunks = split_text_into_chunks(current_chunk, reduced_limit)
            current_chunk = smaller_chunks[0] if smaller_chunks else current_chunk
            logging.warning(
                f"{stage} chunk {chunk_idx + 1}/{total_chunks} truncated (finish_reason=length). "
                f"Retrying with reduced chunk size."
            )

        return "", "", False

    def _extract_structured_data_by_key_batches(
        self,
        extracted_text: str,
        document_type: str,
        template_keys: List[str],
        batch_size: int = 6,
    ) -> Dict[str, Any]:
        """Fallback structured extraction in small key batches.

        This reduces output-size truncation risk by requesting only a few keys
        per call and merging the partial results.
        """
        if not extracted_text or not template_keys:
            return {key: None for key in template_keys}

        merged: Dict[str, Any] = {key: None for key in template_keys}
        key_groups = [
            template_keys[i:i + batch_size]
            for i in range(0, len(template_keys), batch_size)
        ]

        for group_idx, key_group in enumerate(key_groups):
            keys_list = "\n".join([f"- {k}" for k in key_group])

            def _build_prompt(current_chunk_text: str) -> str:
                return f"""You are a strict data extraction assistant.

Document Type: {document_type}
Extract ONLY these keys:
{keys_list}

Text:
{current_chunk_text}

Rules:
1. Return ONLY a valid JSON object.
2. Include all requested keys exactly as provided.
3. If missing, use null.
4. Keep values concise.
5. For list-like fields, limit to first 5 items maximum.
6. Do not include any keys not listed.

JSON output example:
{{
  "{key_group[0]}": null
}}"""

            try:
                response_text, finish_reason, _ = self._invoke_completion_with_retry(
                    prompt_builder=_build_prompt,
                    initial_chunk_text=extracted_text,
                    max_tokens=1400,  # LP (900 -> 1400)
                    timeout=180,
                    chunk_idx=group_idx,
                    total_chunks=len(key_groups),
                    stage="structured fallback batch extraction",
                )
                data, _ = self._parse_json_payload(response_text)
                if isinstance(data, dict):
                    normalized_lookup = {}
                    for k, v in data.items():
                        nk = normalize_key(k)
                        if nk and nk not in normalized_lookup:
                            normalized_lookup[nk] = v
                    for key in key_group:
                        if key in normalized_lookup and normalized_lookup[key] is not None:
                            merged[key] = normalized_lookup[key]
                elif finish_reason == "length":
                    logging.warning(
                        f"Structured fallback batch {group_idx + 1}/{len(key_groups)} "
                        "still truncated after retry."
                    )
            except Exception as e:
                logging.warning(
                    f"Structured fallback batch {group_idx + 1}/{len(key_groups)} failed: {e}"
                )

        return merged
    
    def extract_with_ai(self, image_path: str) -> Tuple[str, float]:
        """Extract text from image using AI with confidence scoring.
        
        Performs OCR on an image file using vision model capabilities.
        Handles image compression, retries, and various error scenarios.
        
        Args:
            image_path: Path to the image file to process.
            
        Returns:
            Tuple[str, float]: (extracted_text, confidence_score) tuple.
                              Returns ("", 0.0) on failure, or error message
                              string with 0.0 confidence.
        """
        max_retries = 2  # Allow 2 total attempts (initial + 1 retry)
        retry_count = 0
        original_image_path = image_path
        compressed_images_to_cleanup: List[str] = []
        
        while retry_count < max_retries:
            try:
                if not os.path.exists(image_path):
                    raise FileNotFoundError(f"Image file not found: {image_path}")
                
                file_size = os.path.getsize(image_path)
                
                # More aggressive initial compression to prevent token limit errors
                # For vision models, we need to be more conservative with image size
                if file_size > 2 * 1024 * 1024:  # 2MB threshold
                    logging.warning(
                        f"Large image detected ({file_size / (1024*1024):.1f}MB). "
                        "Compressing..."
                    )
                    previous_path = image_path
                    image_path = compress_image(image_path, max_size_mb=2, quality=70)
                    if image_path != previous_path:
                        compressed_images_to_cleanup.append(image_path)
                
                with open(image_path, "rb") as image_file:
                    image_data = base64.b64encode(image_file.read()).decode('utf-8')
                
                # Check base64 size and compress further if needed
                base64_size_mb = len(image_data) / (1024 * 1024)
                # For token limits, we need smaller images - reduce threshold
                if base64_size_mb > 3:  # 3MB threshold
                    logging.warning(
                        f"Image still too large ({base64_size_mb:.1f}MB after encoding). "
                        "Further compression..."
                    )
                    # Use aggressive compression for token limit prevention
                    previous_path = image_path
                    image_path = compress_image_aggressive(
                        image_path, max_dimension=2000, quality=60
                    )
                    if image_path != previous_path:
                        compressed_images_to_cleanup.append(image_path)
                    with open(image_path, "rb") as image_file:
                        image_data = base64.b64encode(image_file.read()).decode('utf-8')
                
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": self.OCR_PROMPT},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{image_data}"
                                }
                            }
                        ]
                    }
                ]
                
                # Note: timeout=180 overrides client-level timeout (10s connect, 120s read)
                # This is a total timeout for the entire request
                # Increased to 180s to handle slower API responses (processing can take 120+ seconds)
                completion = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_tokens=4000,
                    temperature=0.1,
                    timeout=180  # Total timeout: 180 seconds (3 minutes) for OCR operations
                )
                
                response_text = completion.choices[0].message.content.strip()
                extracted_text, confidence = parse_ai_response_with_confidence(
                    response_text
                )
                
                # Cleanup compressed images if they were created
                self._cleanup_files(compressed_images_to_cleanup)
                
                return extracted_text, float(confidence)
            
            except FileNotFoundError as e:
                logging.error(f"File not found: {str(e)}")
                self._cleanup_files(compressed_images_to_cleanup)
                return "", 0.0
            
            except Exception as e:
                error_message = str(e).lower()
                
                if ("request body too large" in error_message or
                        "payload too large" in error_message):
                    retry_count += 1
                    if retry_count < max_retries:
                        logging.warning(
                            f"Image too large for API. "
                            f"Attempt {retry_count}/{max_retries}: Compressing further..."
                        )
                        image_path = compress_image(image_path, max_size_mb=1, quality=60)
                        time.sleep(1)
                        continue
                    else:
                        logging.error(
                            f"Image too large after {max_retries} compression attempts"
                        )
                        self._cleanup_files(compressed_images_to_cleanup)
                        return "[Error: Image too large for API processing]", 0.0
                
                elif "timeout" in error_message or "timed out" in error_message:
                    retry_count += 1
                    if retry_count < max_retries:
                        wait_time = 3 * retry_count  # Exponential backoff: 3s, 6s
                        logging.warning(
                            f"Request timeout (attempt {retry_count}/{max_retries}). "
                            f"Retrying in {wait_time} seconds..."
                        )
                        time.sleep(wait_time)
                        continue
                    else:
                        logging.error(f"Timeout after {max_retries} attempts")
                        self._cleanup_files(compressed_images_to_cleanup)
                        return "[Error: Server timeout]", 0.0
                
                elif "connection" in error_message or "connect" in error_message:
                    logging.error(f"Connection error: {str(e)}")
                    self._cleanup_files(compressed_images_to_cleanup)
                    return "[Error: Connection failed]", 0.0
                
                elif "rate limit" in error_message or "429" in error_message:
                    retry_count += 1
                    if retry_count < max_retries:
                        wait_time = 5 * retry_count
                        logging.warning(
                            f"Rate limit reached. Waiting {wait_time}s before retry..."
                        )
                        time.sleep(wait_time)
                        continue
                    else:
                        logging.error("Rate limit exceeded")
                        self._cleanup_files(compressed_images_to_cleanup)
                        return "[Error: Rate limit exceeded]", 0.0
                
                elif ("maximum model length" in error_message or
                      "max_model_len" in error_message or
                      "decoder prompt" in error_message or
                      "token" in error_message):
                    # Token limit error - compress image more aggressively
                    retry_count += 1
                    if retry_count < max_retries:
                        logging.warning(
                            f"Image too large for model context. "
                            f"Attempt {retry_count}/{max_retries}: Aggressively compressing..."
                        )
                        logging.warning(
                            f"Token limit exceeded. Aggressively compressing image "
                            f"(attempt {retry_count})"
                        )
                        
                        # Use aggressive compression with smaller dimensions
                        # Reduce max_dimension progressively: 1500 -> 1200 -> 1000
                        max_dim = [1500, 1200, 1000][min(retry_count - 1, 2)]
                        quality = [50, 40, 30][min(retry_count - 1, 2)]
                        
                        image_path = compress_image_aggressive(
                            image_path, max_dimension=max_dim, quality=quality
                        )
                        
                        # Re-encode image
                        with open(image_path, "rb") as image_file:
                            image_data = base64.b64encode(
                                image_file.read()
                            ).decode('utf-8')
                        
                        # Rebuild messages with compressed image
                        messages = [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": self.OCR_PROMPT},
                                    {
                                        "type": "image_url",
                                        "image_url": {
                                            "url": f"data:image/jpeg;base64,{image_data}"
                                        }
                                    }
                                ]
                            }
                        ]
                        
                        time.sleep(1)
                        continue
                    else:
                        logging.error(
                            f"Token limit exceeded after {max_retries} compression attempts"
                        )
                        self._cleanup_files(compressed_images_to_cleanup)
                        return (
                            "[Error: Image exceeds model token limit even after compression]",
                            0.0
                        )
                
                elif "404" in error_message or "not found" in error_message:
                    # Model not found error - don't retry, return error immediately
                    logging.error(
                        f"Model not found (404) in AI extraction. "
                        f"Model: {self.model}. Error: {str(e)}"
                    )
                    logging.warning(
                        "AI extraction failed - API model endpoint not available."
                    )
                    self._cleanup_files(compressed_images_to_cleanup)
                    return (
                        "[Error: AI model endpoint not available (404 - Model not found)]",
                        0.0
                    )
                
                else:
                    logging.error(f"Unexpected error in AI extraction: {str(e)}")
                    self._cleanup_files(compressed_images_to_cleanup)
                    return f"[Error: {str(e)}]", 0.0
        
        # Cleanup compressed images before returning error
        self._cleanup_files(compressed_images_to_cleanup)
        return "[Error: Maximum retries exceeded]", 0.0
    
    def detect_document_type(self, extracted_text: str) -> Tuple[str, float]:
        """Detect document type from extracted text using LLM.
        
        Uses first chunk only if text exceeds token limit. Returns "others"
        for unknown document types.
        
        Args:
            extracted_text: The extracted text to analyze.
            
        Returns:
            Tuple[str, float]: (document_type, confidence) tuple.
                             Returns ("others", 0.0) for empty text or errors.
        """
        if not extracted_text or not extracted_text.strip():
            return "others", 0.0
        
        # Get available template types
        available_types = get_available_template_types()
        if not available_types:
            logging.warning("No templates available for document type detection")
            return "others", 0.0
        
        # Check token count and use first chunk if needed
        estimated_tokens = estimate_token_count(extracted_text)
        text_to_analyze = extracted_text
        
        if estimated_tokens > DYNAMIC_EXTRACTED_TEXT_LIMIT:
            logging.info(
                f"Text exceeds token limit ({estimated_tokens} > "
                f"{DYNAMIC_EXTRACTED_TEXT_LIMIT}). Using first chunk for "
                "document type detection."
            )
            chunks = split_text_into_chunks(extracted_text, DYNAMIC_EXTRACTED_TEXT_LIMIT)
            if chunks:
                text_to_analyze = chunks[0]
                logging.info(
                    f"Using first chunk ({estimate_token_count(text_to_analyze)} tokens) "
                    "for document type detection"
                )
        
        # Create prompt with template descriptions
        template_descriptions = []
        for doc_type in available_types:
            desc = get_template_description(doc_type)
            template_descriptions.append(f"- {doc_type}: {desc}")
        
        prompt = f"""You are a document classification assistant. Analyze the following extracted text and determine the document type.

Available document types:
{chr(10).join(template_descriptions)}

Extracted text (may be in any language):
{text_to_analyze}

INSTRUCTIONS:
1. Analyze the text content and structure
2. Identify the most appropriate document type from the list above
3. If the document doesn't match any type, respond with "others"
4. Provide your confidence level (0-100%)

OUTPUT FORMAT (JSON):
{{
    "document_type": "invoice",
    "confidence": 95.0,
    "reasoning": "Brief explanation"
}}

Respond ONLY with valid JSON, no additional text:"""
        
        try:
            messages = [
                {
                    "role": "user",
                    "content": prompt
                }
            ]
            
            # Note: timeout=60 overrides client-level timeout
            # Shorter timeout for document type detection (simpler operation)
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=500,
                temperature=0.1,
                timeout=60  # Total timeout: 60 seconds for document type detection
            )
            
            response_text = completion.choices[0].message.content.strip()
            
            # Try to parse JSON response
            try:
                # Remove markdown code blocks if present
                response_text = re.sub(r'```json\s*', '', response_text)
                response_text = re.sub(r'```\s*', '', response_text)
                response_text = response_text.strip()
                
                data = json.loads(response_text)
                doc_type = data.get('document_type', 'unknown').lower()
                confidence = float(data.get('confidence', 0.0))
                
                # Validate document type
                if (doc_type not in available_types and
                        doc_type != 'unknown' and doc_type != 'others'):
                    logging.warning(
                        f"Invalid document type detected: {doc_type}, "
                        "defaulting to others"
                    )
                    doc_type = 'others'
                    confidence = 50.0  # Medium confidence for others
                elif doc_type == 'unknown':
                    # Convert unknown to others for production-ready handling
                    doc_type = 'others'
                    confidence = max(confidence, 30.0)  # Minimum confidence for others
                
                return doc_type, confidence
                
            except json.JSONDecodeError:
                # Fallback: try to extract document type from text
                response_lower = response_text.lower()
                for doc_type in available_types:
                    if doc_type in response_lower:
                        return doc_type, 70.0
                
                # Try to extract confidence if present
                confidence_match = re.search(
                    r'confidence[:\s]*(\d+(?:\.\d+)?)', response_lower
                )
                confidence = (
                    float(confidence_match.group(1))
                    if confidence_match else 30.0
                )
                
                # Return "others" instead of "unknown" for production-ready handling
                return "others", confidence
                
        except Exception as e:
            error_message = str(e).lower()
            
            # Check for 404/model not found errors first
            if "404" in error_message or "not found" in error_message:
                logging.error(
                    f"Model not found (404) in document type detection. "
                    f"Model: {self.model}. Error: {str(e)}"
                )
                logging.warning(
                    "Document type detection failed - API model endpoint not available. "
                    "Returning 'others' with low confidence."
                )
                return "others", 0.0
            else:
                logging.error(f"Error in document type detection: {str(e)}")
                return "others", 0.0
    
    def extract_structured_data(
        self,
        extracted_text: str,
        document_type: str,
        template_keys: List[str]
    ) -> Dict[str, Any]:
        """Extract structured data from text based on template keys using LLM.
        
        Handles token limits by processing text in chunks iteratively.
        
        Args:
            extracted_text: The extracted text to process.
            document_type: Document type name for context.
            template_keys: List of field names to extract.
            
        Returns:
            Dict[str, Any]: Dictionary with key-value pairs. Keys are from
                          template_keys, values are extracted or None.
        """
        if not extracted_text or not extracted_text.strip():
            return {key: None for key in template_keys}
        
        if not template_keys:
            return {}
        
        self._last_structured_extraction_meta = {
            "mapping_status": "success",
            "mapping_error": None,
            "parse_failed_chunks": [],
            "truncation_retries": 0,
        }

        # Check token count and split into chunks if needed
        estimated_tokens = estimate_token_count(extracted_text)

        prompt_template = """You are a data extraction assistant. Extract structured information from the following document text based on the specified keys.

Document Type: {document_type}
Template Keys to Extract:
{keys_list}

Extracted Text (may be in any language):
{chunk_text}
"""
        chunk_limit = self._compute_chunk_token_limit(prompt_template, output_tokens=2000)

        if estimated_tokens <= chunk_limit:
            # Text fits in one chunk - use original flow
            chunks = [extracted_text]
        else:
            # Split into chunks
            chunks = split_text_into_chunks(extracted_text, chunk_limit)
            logging.info(
                f"Text exceeds token limit ({estimated_tokens} > "
                f"{chunk_limit}). Split into {len(chunks)} chunks "
                "for structured extraction."
            )
        
        # Create prompt template with template keys
        keys_list = "\n".join([f"- {key}" for key in template_keys])
        
        all_results = []
        
        # Process each chunk iteratively
        for chunk_idx, chunk_text in enumerate(chunks):
            try:
                def _build_prompt(current_chunk_text: str) -> str:
                    return f"""You are a data extraction assistant. Extract structured information from the following document text based on the specified keys.

Document Type: {document_type}
Template Keys to Extract:
{keys_list}

Extracted Text (may be in any language):
{current_chunk_text}

INSTRUCTIONS:
1. Extract values for each key from the text
2. If a value is not found, use null
3. Preserve original formatting (dates, numbers, etc.)
4. For list/array fields (like items, transactions), return as JSON array
5. Handle multilingual text appropriately
{f"6. This is chunk {chunk_idx + 1} of {len(chunks)}. Extract any relevant information from this portion." if len(chunks) > 1 else ""}

OUTPUT FORMAT (JSON):
Return a JSON object with all keys and their extracted values. Example:
{{
    "invoice_number": "INV-2024-001",
    "invoice_date": "2024-01-15",
    "vendor_name": "ABC Company",
    "total_amount": "5000.00",
    "currency": "USD"
}}

Respond ONLY with valid JSON, no additional text:"""
                response_text, finish_reason, retried_for_length = self._invoke_completion_with_retry(
                    prompt_builder=_build_prompt,
                    initial_chunk_text=chunk_text,
                    max_tokens=3200,  # LP (2000 -> 3200)
                    timeout=300,
                    chunk_idx=chunk_idx,
                    total_chunks=len(chunks),
                    stage="structured extraction",
                )
                if retried_for_length:
                    self._last_structured_extraction_meta["truncation_retries"] += 1

                try:
                    data, _ = self._parse_json_payload(response_text)
                    
                    # Build normalized lookup so LLM response keys (e.g. "Invoice Number")
                    # match template keys (e.g. "invoice_number")
                    normalized_lookup = {}
                    if isinstance(data, dict):
                        for k, v in data.items():
                            nk = normalize_key(k)
                            if nk and nk not in normalized_lookup:
                                normalized_lookup[nk] = v
                    
                    # Ensure all template keys are present in response
                    chunk_result = {}
                    for key in template_keys:
                        chunk_result[key] = normalized_lookup.get(key, None)
                    
                    all_results.append(chunk_result)
                    extracted_count = len([
                        k for k, v in chunk_result.items() if v is not None
                    ])
                    logging.info(
                        f"Processed chunk {chunk_idx + 1}/{len(chunks)} - "
                        f"extracted {extracted_count} fields"
                    )
                    
                except json.JSONDecodeError as e:
                    logging.error(
                        f"Error parsing structured data JSON for chunk "
                        f"{chunk_idx + 1}: {str(e)}"
                    )
                    logging.error(f"Response text: {response_text[:500]}")
                    self._last_structured_extraction_meta["parse_failed_chunks"].append(chunk_idx + 1)
                    self._last_structured_extraction_meta["mapping_status"] = "partial_success"
                    self._last_structured_extraction_meta["mapping_error"] = (
                        f"Structured JSON parse failed at chunk {chunk_idx + 1}"
                    )
                    if finish_reason:
                        logging.warning(
                            f"Structured extraction finish_reason for failed chunk "
                            f"{chunk_idx + 1}: {finish_reason}"
                        )
                    # Add empty result for this chunk
                    all_results.append({key: None for key in template_keys})
                    
            except Exception as e:
                error_message = str(e).lower()
                
                # Check for token limit errors
                if ("maximum model length" in error_message or
                        "max_model_len" in error_message or
                        "context length" in error_message or
                        ("token" in error_message and "400" in error_message)):
                    logging.error(
                        f"Token limit error in chunk {chunk_idx + 1}: {str(e)}"
                    )
                    logging.warning(
                        f"Chunk {chunk_idx + 1} still too large. Skipping this chunk."
                    )
                    all_results.append({key: None for key in template_keys})
                    continue
                
                # Check for 404/model not found errors
                elif "404" in error_message or "not found" in error_message:
                    logging.error(
                        f"Model not found (404) in structured data extraction. "
                        f"Model: {self.model}. Error: {str(e)}"
                    )
                    logging.warning(
                        "Structured data extraction failed - API model endpoint "
                        "not available. Returning empty data."
                    )
                    return {key: None for key in template_keys}
                else:
                    logging.error(
                        f"Error in structured data extraction for chunk "
                        f"{chunk_idx + 1}: {str(e)}"
                    )
                    all_results.append({key: None for key in template_keys})
        
        # Merge results from all chunks
        if all_results:
            merged_result = merge_extraction_results(all_results)
            # Build normalized lookup from merged result so keys match template_keys
            merged_normalized = {}
            if isinstance(merged_result, dict):
                for k, v in merged_result.items():
                    nk = normalize_key(k)
                    if nk and nk not in merged_normalized:
                        merged_normalized[nk] = v
            # Ensure all template keys are present with correct names
            final_result = {}
            for key in template_keys:
                final_result[key] = merged_normalized.get(key, None)
            if all(
                value is None for value in final_result.values()
            ) and self._last_structured_extraction_meta["parse_failed_chunks"]:
                logging.warning(
                    "Structured extraction returned all-null after parse failures; "
                    "attempting key-batch fallback extraction."
                )
                fallback_result = self._extract_structured_data_by_key_batches(
                    extracted_text=extracted_text,
                    document_type=document_type,
                    template_keys=template_keys,
                )
                if any(v is not None for v in fallback_result.values()):
                    self._last_structured_extraction_meta["mapping_status"] = "partial_success"
                    self._last_structured_extraction_meta["mapping_error"] = (
                        "Primary structured JSON parse failed; recovered via key-batch fallback."
                    )
                    return fallback_result
                self._last_structured_extraction_meta["mapping_status"] = "failed"
            return final_result
        else:
            self._last_structured_extraction_meta["mapping_status"] = "failed"
            self._last_structured_extraction_meta["mapping_error"] = (
                "No structured extraction chunks were produced."
            )
            return {key: None for key in template_keys}
    
    def extract_dynamic_key_value_pairs(self, extracted_text: str) -> Dict[str, Any]:
        """Extract key-value pairs dynamically from text without predefined keys.
        
        This method is used for "others" or "unknown" document types.
        Handles token limits by processing text in chunks iteratively.
        
        Args:
            extracted_text: The extracted text to process.
            
        Returns:
            Dict[str, Any]: Dictionary with dynamically generated key-value pairs.
                          Returns empty dict for empty input.
        """
        if not extracted_text or not extracted_text.strip():
            return {}
        
        self._last_dynamic_extraction_meta = {
            "mapping_status": "success",
            "mapping_error": None,
            "parse_failed_chunks": [],
            "truncation_retries": 0,
        }

        # Check token count and split into chunks if needed
        estimated_tokens = estimate_token_count(extracted_text)

        prompt_template = """You are a data extraction assistant. Analyze the following document text and extract all important information as key-value pairs.

Extracted Text (may be in any language):
{chunk_text}
"""
        chunk_limit = self._compute_chunk_token_limit(prompt_template, output_tokens=3000)

        if estimated_tokens <= chunk_limit:
            # Text fits in one chunk - use original flow
            chunks = [extracted_text]
        else:
            # Split into chunks
            chunks = split_text_into_chunks(extracted_text, chunk_limit)
            logging.info(
                f"Text exceeds token limit ({estimated_tokens} > "
                f"{chunk_limit}). Split into {len(chunks)} chunks "
                "for dynamic extraction."
            )
        
        all_results = []
        
        # Process each chunk iteratively
        for chunk_idx, chunk_text in enumerate(chunks):
            try:
                def _build_prompt(current_chunk_text: str) -> str:
                    return f"""You are a data extraction assistant. Analyze the following document text and extract all important information as key-value pairs.

Extracted Text (may be in any language):
{current_chunk_text}

INSTRUCTIONS:
1. Identify all important fields, labels, and values in the document
2. Extract key-value pairs where keys are field names/labels and values are the corresponding data
3. Use descriptive, lowercase keys with underscores (e.g., "document_number", "issue_date", "total_amount")
4. Extract dates, numbers, names, addresses, amounts, IDs, and any other structured information
5. For repeating items (like line items, transactions), create arrays
6. Preserve original formatting for dates, numbers, and text
7. If a value is not found or unclear, use null
8. Focus on extracting most important key-value pairs
9. Handle multilingual text appropriately
{f"10. This is chunk {chunk_idx + 1} of {len(chunks)}. Extract any relevant information from this portion." if len(chunks) > 1 else ""}

OUTPUT FORMAT (JSON):
Return a JSON object with key-value pairs. Example:
{{
    "document_number": "DOC-2024-001",
    "date": "2024-01-15",
    "sender_name": "ABC Company",
    "sender_address": "123 Main St, City, Country",
    "recipient_name": "XYZ Corp",
    "recipient_address": "456 Oak Ave, City, Country",
    "subject": "Document Title",
    "total_amount": "5000.00",
    "currency": "USD",
    "items": [
        {{"description": "Item 1", "quantity": 10, "price": "100.00"}},
        {{"description": "Item 2", "quantity": 5, "price": "200.00"}}
    ],
    "notes": "Additional information"
}}

Respond ONLY with valid JSON, no additional text:"""
                response_text, finish_reason, retried_for_length = self._invoke_completion_with_retry(
                    prompt_builder=_build_prompt,
                    initial_chunk_text=chunk_text,
                    max_tokens=4200,  # LP (3000 -> 4200)
                    timeout=180,
                    chunk_idx=chunk_idx,
                    total_chunks=len(chunks),
                    stage="dynamic extraction",
                )
                if retried_for_length:
                    self._last_dynamic_extraction_meta["truncation_retries"] += 1

                try:
                    data, _ = self._parse_json_payload(response_text)
                    
                    # Ensure it's a dictionary
                    if isinstance(data, dict):
                        all_results.append(data)
                        extracted_count = len([
                            k for k, v in data.items() if v is not None
                        ])
                        logging.info(
                            f"Processed chunk {chunk_idx + 1}/{len(chunks)} - "
                            f"extracted {extracted_count} key-value pairs"
                        )
                    else:
                        logging.warning(
                            f"Dynamic extraction returned non-dict type for chunk "
                            f"{chunk_idx + 1}: {type(data)}"
                        )
                        all_results.append({})
                    
                except json.JSONDecodeError as e:
                    logging.error(
                        f"Error parsing dynamic extraction JSON for chunk "
                        f"{chunk_idx + 1}: {str(e)}"
                    )
                    logging.error(f"Response text: {response_text[:500]}")
                    self._last_dynamic_extraction_meta["parse_failed_chunks"].append(chunk_idx + 1)
                    self._last_dynamic_extraction_meta["mapping_status"] = "partial_success"
                    self._last_dynamic_extraction_meta["mapping_error"] = (
                        f"Dynamic JSON parse failed at chunk {chunk_idx + 1}"
                    )
                    if finish_reason:
                        logging.warning(
                            f"Dynamic extraction finish_reason for failed chunk "
                            f"{chunk_idx + 1}: {finish_reason}"
                        )
                    all_results.append({})
                    
            except Exception as e:
                error_message = str(e).lower()
                
                # Check for token limit errors
                if ("maximum model length" in error_message or
                        "max_model_len" in error_message or
                        "context length" in error_message or
                        ("token" in error_message and "400" in error_message)):
                    logging.error(
                        f"Token limit error in chunk {chunk_idx + 1}: {str(e)}"
                    )
                    logging.warning(
                        f"Chunk {chunk_idx + 1} still too large. Skipping this chunk."
                    )
                    all_results.append({})
                    continue
                
                # Check for 404/model not found errors
                elif "404" in error_message or "not found" in error_message:
                    logging.error(
                        f"Model not found (404) in dynamic extraction. "
                        f"Model: {self.model}. Error: {str(e)}"
                    )
                    logging.warning(
                        "Dynamic extraction failed - API model endpoint not available. "
                        "Returning empty data."
                    )
                    return {}
                else:
                    logging.error(
                        f"Error in dynamic key-value extraction for chunk "
                        f"{chunk_idx + 1}: {str(e)}"
                    )
                    all_results.append({})
        
        # Merge results from all chunks
        if all_results:
            merged_result = merge_extraction_results(all_results)
            if not merged_result and self._last_dynamic_extraction_meta["parse_failed_chunks"]:
                self._last_dynamic_extraction_meta["mapping_status"] = "failed"
            return merged_result
        else:
            self._last_dynamic_extraction_meta["mapping_status"] = "failed"
            self._last_dynamic_extraction_meta["mapping_error"] = (
                "No dynamic extraction chunks were produced."
            )
            return {}

    def get_last_structured_extraction_meta(self) -> Dict[str, Any]:
        """Get metadata from the last structured extraction call."""
        return dict(self._last_structured_extraction_meta or {})

    def get_last_dynamic_extraction_meta(self) -> Dict[str, Any]:
        """Get metadata from the last dynamic extraction call."""
        return dict(self._last_dynamic_extraction_meta or {})
    
    def summarize_text(self, extracted_text: str) -> str:
        """Summarize extracted text using LLM, handling mixed languages.
        
        Generates a concise summary of the extracted text while preserving
        important details like dates, numbers, names, and amounts. Handles
        multilingual content effectively.
        
        Args:
            extracted_text: The extracted text to summarize. Can contain
                          mixed languages.
            
        Returns:
            str: A concise summary of the extracted text. Returns empty string
                on failure or for empty input.
        """
        if not extracted_text or not extracted_text.strip():
            return ""
        
        # Check token count and split into chunks if needed
        estimated_tokens = estimate_token_count(extracted_text)
        
        # For summarization, we can process longer texts by summarizing chunks
        # and then summarizing the summaries if needed
        if estimated_tokens <= DYNAMIC_EXTRACTED_TEXT_LIMIT:
            # Text fits in one chunk - summarize directly
            text_to_summarize = extracted_text
        else:
            # Split into chunks and summarize each, then combine
            chunks = split_text_into_chunks(extracted_text, DYNAMIC_EXTRACTED_TEXT_LIMIT)
            logging.info(
                f"Text exceeds token limit ({estimated_tokens} > "
                f"{DYNAMIC_EXTRACTED_TEXT_LIMIT}). Split into {len(chunks)} chunks "
                "for summarization."
            )
            
            # Summarize each chunk
            chunk_summaries = []
            for chunk_idx, chunk_text in enumerate(chunks):
                try:
                    chunk_summary = self._summarize_chunk(chunk_text, chunk_idx + 1, len(chunks))
                    if chunk_summary:
                        chunk_summaries.append(chunk_summary)
                except Exception as e:
                    logging.error(f"Error summarizing chunk {chunk_idx + 1}: {str(e)}")
                    # Continue with other chunks even if one fails
                    continue
            
            if not chunk_summaries:
                return ""
            
            # If we have multiple chunk summaries, combine them
            if len(chunk_summaries) == 1:
                return chunk_summaries[0]
            
            # Combine chunk summaries into final summary
            combined_text = "\n\n".join(chunk_summaries)
            combined_tokens = estimate_token_count(combined_text)
            
            if combined_tokens <= DYNAMIC_EXTRACTED_TEXT_LIMIT:
                # Summarize the combined summaries
                text_to_summarize = combined_text
            else:
                # If combined summaries are still too long, summarize them in chunks
                combined_chunks = split_text_into_chunks(combined_text, DYNAMIC_EXTRACTED_TEXT_LIMIT)
                final_summaries = []
                for chunk in combined_chunks:
                    try:
                        summary = self._summarize_chunk(chunk, 1, 1)
                        if summary:
                            final_summaries.append(summary)
                    except Exception as e:
                        logging.error(f"Error in final summarization: {str(e)}")
                        continue
                
                if final_summaries:
                    text_to_summarize = "\n\n".join(final_summaries)
                else:
                    return ""
        
        # Summarize the text (either original or combined chunk summaries)
        try:
            return self._summarize_chunk(text_to_summarize, 1, 1)
        except Exception as e:
            logging.error(f"Error in final summarization: {str(e)}")
            return ""
    
    def _summarize_chunk(self, text: str, chunk_num: int = 1, total_chunks: int = 1) -> str:
        """Internal method to summarize a single chunk of text.
        
        Args:
            text: The text chunk to summarize.
            chunk_num: Current chunk number (for logging).
            total_chunks: Total number of chunks (for logging).
            
        Returns:
            str: Summary of the text chunk. Returns empty string on failure.
        """
        prompt = f"""You are a document summarization assistant. Create a concise, comprehensive summary of the following extracted text.

Extracted Text (may contain mixed languages):
{text}

CRITICAL INSTRUCTIONS:
1. PRESERVE EXACT LANGUAGE MIX: If the original text has both Hindi and English, your summary MUST also have both Hindi and English in the same places. DO NOT convert everything to one language.
2. PRESERVE ORIGINAL LANGUAGE(S): DO NOT translate any part of the text. If a section is in Hindi, keep it in Hindi. If a section is in English, keep it in English. If sections are in both languages side-by-side, preserve that exact structure.
3. NO TRANSLATION: Your task is to SUMMARIZE, not translate. Keep each part in its original language exactly as it appears.
4. NO MARKDOWN FORMATTING: Do NOT use markdown syntax like **bold**, *italic*, # headers, --- separators, or any other markdown formatting. Write plain text only.
5. Create a clear, concise summary that captures all important information
6. Preserve critical details exactly as they appear: dates, numbers, names, addresses, amounts, document numbers, and key facts - in their original language
7. Maintain the original script/writing system (Devanagari, Latin, etc.) used in the source text
8. MIXED LANGUAGE HANDLING: If the document has "RESERVE BANK OF INDIA" in English and "भारतीय रिज़र्व बैंक" in Hindi, your summary should preserve BOTH, not translate one to the other
9. Keep the summary comprehensive but concise
10. Use plain text formatting only - use line breaks, spacing, and simple text structure
{f"11. This is chunk {chunk_num} of {total_chunks}. Focus on summarizing this portion." if total_chunks > 1 else ""}

OUTPUT FORMAT:
Provide a well-structured summary that PRESERVES THE EXACT LANGUAGE MIX of the source text:
- If original has Hindi, keep Hindi in summary
- If original has English, keep English in summary  
- If original has both languages together, keep both in summary
- Main topic/purpose (in original language(s))
- Key information and details (in original language(s))
- Important dates, numbers, and names (preserve original format and language)
- Any critical facts or findings (in original language(s))

FORMATTING RULES:
- Use plain text only (NO markdown, NO **, NO *, NO #, NO ---)
- Use line breaks and spacing for structure
- Use simple text formatting like colons, dashes, and line breaks
- Write naturally in the original language(s) - preserve the exact language mix

EXAMPLES:
- If original has "भारतीय रिज़र्व बैंक / RESERVE BANK OF INDIA", summary should have the same mix
- If original has "गवर्नर / GOVERNOR", summary should preserve both
- If original has English-only sections, keep them in English
- If original has Hindi-only sections, keep them in Hindi

IMPORTANT: 
- Preserve the EXACT language mix - do not unify to one language
- Write each part in its original language exactly as it appears
- Do not translate any part to another language
- Do not use any markdown formatting - plain text only

Respond with ONLY the summary text in plain text format, preserving the exact language mix, no markdown, no additional commentary or labels:"""
        
        try:
            messages = [
                {
                    "role": "user",
                    "content": prompt
                }
            ]
            
            # Use timeout similar to other extraction methods
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=2000,  # Allow sufficient tokens for summary
                temperature=0.1,  # Low temperature for consistent summarization
                timeout=180  # Total timeout: 180 seconds (3 minutes) for summarization
            )
            
            response_text = completion.choices[0].message.content.strip()
            # Clean markdown formatting from response
            cleaned_summary = self._clean_markdown_formatting(response_text)
            return cleaned_summary
            
        except Exception as e:
            error_message = str(e).lower()
            
            # Check for 404/model not found errors
            if "404" in error_message or "not found" in error_message:
                logging.error(
                    f"Model not found (404) in text summarization. "
                    f"Model: {self.model}. Error: {str(e)}"
                )
                logging.warning(
                    "Text summarization failed - API model endpoint not available."
                )
                return ""
            
            # Check for token limit errors
            elif ("maximum model length" in error_message or
                  "max_model_len" in error_message or
                  "context length" in error_message or
                  ("token" in error_message and "400" in error_message)):
                logging.error(f"Token limit error in summarization: {str(e)}")
                logging.warning("Text too large for summarization. Returning empty summary.")
                return ""
            
            else:
                logging.error(f"Error in text summarization: {str(e)}")
                return ""
    
    def _clean_markdown_formatting(self, text: str) -> str:
        """Remove markdown formatting from text.
        
        Strips common markdown syntax like **bold**, *italic*, # headers,
        --- separators, and other markdown elements while preserving
        the actual content.
        
        Args:
            text: Text that may contain markdown formatting.
            
        Returns:
            str: Cleaned text without markdown formatting.
        """
        if not text:
            return text
        
        import re
        
        # Remove markdown bold (**text** or __text__)
        text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)
        text = re.sub(r'__(.+?)__', r'\1', text)
        
        # Remove markdown italic (*text* or _text_)
        text = re.sub(r'(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)', r'\1', text)
        text = re.sub(r'(?<!_)_(?!_)(.+?)(?<!_)_(?!_)', r'\1', text)
        
        # Remove markdown headers (# Header, ## Header, etc.)
        text = re.sub(r'^#{1,6}\s+(.+)$', r'\1', text, flags=re.MULTILINE)
        
        # Remove markdown horizontal rules (---, ***, ___)
        text = re.sub(r'^[-*_]{3,}\s*$', '', text, flags=re.MULTILINE)
        
        # Remove markdown code blocks (```code``` or `code`)
        text = re.sub(r'```[\s\S]*?```', '', text)
        text = re.sub(r'`([^`]+)`', r'\1', text)
        
        # Remove markdown links [text](url)
        text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)
        
        # Remove markdown images ![alt](url)
        text = re.sub(r'!\[([^\]]*)\]\([^\)]+\)', r'\1', text)
        
        # Remove markdown lists markers (-, *, +, 1.)
        text = re.sub(r'^[\s]*[-*+]\s+', '', text, flags=re.MULTILINE)
        text = re.sub(r'^\d+\.\s+', '', text, flags=re.MULTILINE)
        
        # Clean up multiple consecutive newlines (max 2)
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        # Strip leading/trailing whitespace
        text = text.strip()
        
        return text
    
    def _cleanup_files(self, file_paths: List[str]) -> None:
        """Clean up temporary files.
        
        Args:
            file_paths: List of file paths to clean up.
        """
        for file_path in file_paths:
            try:
                cleanup_file(file_path)
            except Exception:
                pass


# ============================================================================
# Global singleton instance for backward compatibility
# ============================================================================

_ai_service = AIService()

# Get OpenAI client for backward compatibility
client = _ai_service.client


# ============================================================================
# Function-based API for backward compatibility
# ============================================================================

def extract_with_ai(image_path: str) -> Tuple[str, float]:
    """Extract text from image using AI with confidence scoring.
    
    Backward compatibility function that delegates to AIService.
    
    Args:
        image_path: Path to the image file to process.
        
    Returns:
        Tuple[str, float]: (extracted_text, confidence_score) tuple.
    """
    return _ai_service.extract_with_ai(image_path)


def detect_document_type(extracted_text: str) -> Tuple[str, float]:
    """Detect document type from extracted text using LLM.
    
    Backward compatibility function that delegates to AIService.
    
    Args:
        extracted_text: The extracted text to analyze.
        
    Returns:
        Tuple[str, float]: (document_type, confidence) tuple.
    """
    return _ai_service.detect_document_type(extracted_text)


def extract_structured_data(
    extracted_text: str,
    document_type: str,
    template_keys: List[str]
) -> Dict[str, Any]:
    """Extract structured data from text based on template keys using LLM.
    
    Backward compatibility function that delegates to AIService.
    
    Args:
        extracted_text: The extracted text to process.
        document_type: Document type name for context.
        template_keys: List of field names to extract.
        
    Returns:
        Dict[str, Any]: Dictionary with key-value pairs.
    """
    return _ai_service.extract_structured_data(
        extracted_text, document_type, template_keys
    )


def extract_dynamic_key_value_pairs(extracted_text: str) -> Dict[str, Any]:
    """Extract key-value pairs dynamically from text without predefined keys.
    
    Backward compatibility function that delegates to AIService.
    
    Args:
        extracted_text: The extracted text to process.
        
    Returns:
        Dict[str, Any]: Dictionary with dynamically generated key-value pairs.
    """
    return _ai_service.extract_dynamic_key_value_pairs(extracted_text)


def summarize_text(extracted_text: str) -> str:
    """Summarize extracted text using LLM, handling mixed languages.
    
    Backward compatibility function that delegates to AIService.
    
    Args:
        extracted_text: The extracted text to summarize. Can contain
                      mixed languages.
        
    Returns:
        str: A concise summary of the extracted text.
    """
    return _ai_service.summarize_text(extracted_text)


def get_last_structured_extraction_meta() -> Dict[str, Any]:
    """Backward compatibility accessor for structured extraction metadata."""
    return _ai_service.get_last_structured_extraction_meta()


def get_last_dynamic_extraction_meta() -> Dict[str, Any]:
    """Backward compatibility accessor for dynamic extraction metadata."""
    return _ai_service.get_last_dynamic_extraction_meta()
