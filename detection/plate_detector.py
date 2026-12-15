"""
Smart Park — License Plate Detector & OCR
Two-stage pipeline: YOLOv8 plate detection → EasyOCR text extraction
"""

import cv2
import re
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import logging
logger = logging.getLogger("smart_park")

from config.settings import (
    PLATE_CONFIDENCE, INDIAN_PLATE_REGEX, MODELS_DIR,
    PLATE_MODEL_PATH, FALLBACK_PLATE_MODEL,
)

# Lazy imports — these are heavy, load only when needed
_easyocr_reader = None
_plate_model = None


def _get_ocr_reader():
    """Lazy-load EasyOCR reader (takes ~2-3 seconds first time)."""
    global _easyocr_reader
    if _easyocr_reader is None:
        import easyocr
        _easyocr_reader = easyocr.Reader(['en'], gpu=True)
        logger.info("EasyOCR reader initialized")
    return _easyocr_reader


def _get_plate_model():
    """Lazy-load plate detection model."""
    global _plate_model
    if _plate_model is None:
        from ultralytics import YOLO
        custom_path = PLATE_MODEL_PATH
        if custom_path.exists():
            _plate_model = YOLO(str(custom_path))
            logger.info(f"Loaded custom plate model: {custom_path}")
        else:
            # Use pretrained YOLOv8 — we'll detect plates as a general object
            # For best results, fine-tune on plate dataset
            _plate_model = YOLO(FALLBACK_PLATE_MODEL)
            logger.warning(f"No custom plate model found at {custom_path}. "
                           f"Using pretrained {FALLBACK_PLATE_MODEL}. "
                           "Fine-tune on a plate dataset for better results.")
    return _plate_model


class PlateDetector:
    """Detects and reads license plates from vehicle images."""

    def __init__(self):
        self.confidence_threshold = PLATE_CONFIDENCE
        self.plate_pattern = re.compile(INDIAN_PLATE_REGEX)

    def detect_and_read(self, vehicle_image: np.ndarray) -> Dict:
        """
        Full pipeline: detect plate region → preprocess → OCR → validate.

        Args:
            vehicle_image: Cropped image of a single vehicle (BGR)

        Returns:
            Dict with keys:
                - plate_text: extracted text (or None)
                - plate_bbox: [x1, y1, x2, y2] relative to vehicle_image
                - plate_image: cropped plate image
                - confidence: OCR confidence
                - is_valid: whether text matches Indian plate format
                - raw_texts: all OCR candidates
        """
        # Step 1: Detect plate region
        plate_region = self._detect_plate_region(vehicle_image)

        if plate_region is None:
            # Fallback: try OCR on entire vehicle image
            logger.debug("No plate region detected, attempting OCR on full image")
            plate_crop = vehicle_image
            plate_bbox = [0, 0, vehicle_image.shape[1], vehicle_image.shape[0]]
            processed = plate_crop  # Do NOT apply plate preprocessing to the whole motorcycle!
        else:
            plate_bbox = plate_region["bbox"]
            x1, y1, x2, y2 = plate_bbox
            # Add padding around plate
            pad = 10
            h, w = vehicle_image.shape[:2]
            x1 = max(0, x1 - pad)
            y1 = max(0, y1 - pad)
            x2 = min(w, x2 + pad)
            y2 = min(h, y2 + pad)
            plate_crop = vehicle_image[y1:y2, x1:x2]
            if plate_crop.size == 0:
                return self._empty_result()
            # Step 2: Preprocess plate image
            processed = self._preprocess_plate(plate_crop)

        if plate_crop.size == 0:
            return self._empty_result()

        # Step 3: OCR (Pass 1 - Preprocessed)
        ocr_result = self._run_ocr(processed)
        best_text, confidence, raw_texts = self._extract_best_plate(ocr_result)
        is_valid = bool(self.plate_pattern.match(best_text)) if best_text else False

        # Step 3.5: OCR (Pass 2 - Raw Grayscale Fallback)
        if not is_valid:
            logger.debug("Pass 1 OCR failed validation, trying raw grayscale fallback")
            
            # Enlarge image for EasyOCR (it struggles with tiny text)
            h, w = plate_crop.shape[:2]
            scale = 100 / h if h > 0 else 1
            resized = cv2.resize(plate_crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale != 1 else plate_crop
            gray_raw = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY) if len(resized.shape) == 3 else resized
            
            ocr_result_2 = self._run_ocr(gray_raw)
            best_text_2, conf_2, raw_texts_2 = self._extract_best_plate(ocr_result_2)
            is_valid_2 = bool(self.plate_pattern.match(best_text_2)) if best_text_2 else False
            
            # Use Pass 2 result if it's valid, OR if it has higher confidence
            if is_valid_2 or (conf_2 > confidence and best_text_2):
                best_text = best_text_2
                confidence = conf_2
                raw_texts = raw_texts_2
                is_valid = is_valid_2

        return {
            "plate_text": best_text,
            "plate_bbox": plate_bbox,
            "plate_image": plate_crop,
            "confidence": confidence,
            "is_valid": is_valid,
            "raw_texts": raw_texts,
        }

    def _detect_plate_region(self, image: np.ndarray) -> Optional[Dict]:
        """Detect license plate bounding box in image using YOLO."""
        model = _get_plate_model()
        results = model(image, conf=self.confidence_threshold, verbose=False)

        best = None
        best_conf = 0

        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                conf = float(box.conf[0].cpu().numpy())
                if conf > best_conf:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    best = {
                        "bbox": [int(x1), int(y1), int(x2), int(y2)],
                        "confidence": conf,
                    }
                    best_conf = conf

        return best

    def _preprocess_plate(self, plate_image: np.ndarray) -> np.ndarray:
        """
        Preprocess plate image for better OCR accuracy.
        Steps: resize → grayscale → CLAHE → deskew → threshold
        """
        img = plate_image.copy()

        # Resize to standard height (improves OCR consistency)
        target_height = 100
        h, w = img.shape[:2]
        if h > 0:
            scale = target_height / h
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

        # Convert to grayscale
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img

        # CLAHE — Contrast Limited Adaptive Histogram Equalization
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)

        # Deskew
        enhanced = self._deskew(enhanced)

        # Bilateral filter (reduces noise while keeping edges)
        filtered = cv2.bilateralFilter(enhanced, 11, 17, 17)

        # Adaptive threshold
        binary = cv2.adaptiveThreshold(
            filtered, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )

        return binary

    def _deskew(self, image: np.ndarray) -> np.ndarray:
        """Correct skew in plate image using minimum area rectangle."""
        coords = np.column_stack(np.where(image > 0))
        if len(coords) < 5:
            return image

        angle = cv2.minAreaRect(coords)[-1]

        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle

        if abs(angle) > 15:  # Only deskew if skew is significant
            return image

        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(image, M, (w, h),
                                  flags=cv2.INTER_CUBIC,
                                  borderMode=cv2.BORDER_REPLICATE)
        return rotated

    def _run_ocr(self, image: np.ndarray) -> list:
        """Run EasyOCR on processed plate image."""
        reader = _get_ocr_reader()
        try:
            results = reader.readtext(image, detail=1, paragraph=False)
            logger.debug(f"Raw OCR results: {results}")
            return results
        except Exception as e:
            logger.error(f"OCR error: {e}")
            return []

    def _extract_best_plate(self, ocr_results: list) -> Tuple[Optional[str], float, List[str]]:
        """
        Extract the best plate number from OCR results.
        Combines all text to handle multiline plates.
        """
        if not ocr_results:
            return None, 0.0, []

        raw_texts = []
        combined_text = ""
        avg_conf = 0.0

        for (bbox, text, conf) in ocr_results:
            cleaned = self._clean_plate_text(text)
            raw_texts.append(text)
            if cleaned:
                combined_text += cleaned + " "
                avg_conf += conf

        if not raw_texts:
            logger.debug("OCR returned no text at all")
            return None, 0.0, []

        avg_conf = avg_conf / len(raw_texts)
        combined_text = combined_text.strip()

        logger.debug(f"OCR raw texts: {raw_texts}")
        logger.debug(f"OCR combined: '{combined_text}'")

        # Try to find a valid Indian plate format anywhere in the combined string
        # Use regex search instead of match (match only checks start of string)
        plate_search = self.plate_pattern.search(combined_text)
        
        if plate_search:
            return plate_search.group(0), avg_conf, raw_texts

        # If no valid format found, return the longest cleaned chunk (fallback)
        candidates = [self._clean_plate_text(t) for t in raw_texts if len(self._clean_plate_text(t)) >= 4]
        if candidates:
            candidates.sort(key=len, reverse=True)
            return candidates[0], avg_conf, raw_texts
            
        return None, 0.0, raw_texts

    def _clean_plate_text(self, text: str) -> str:
        """Clean OCR output to extract plate-like text."""
        # Remove special characters except spaces
        cleaned = re.sub(r'[^A-Za-z0-9\s]', '', text)
        # Uppercase
        cleaned = cleaned.upper().strip()
        # Remove excessive spaces
        cleaned = re.sub(r'\s+', ' ', cleaned)
        return cleaned

    def _empty_result(self) -> Dict:
        """Return empty result when detection fails."""
        return {
            "plate_text": None,
            "plate_bbox": None,
            "plate_image": None,
            "confidence": 0.0,
            "is_valid": False,
            "raw_texts": [],
        }
