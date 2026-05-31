from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from utils.config import settings
from utils.logger import build_logger
from utils.models import DetectedEvent, EventType, VideoFrame
from utils.queue_bus import EventBus

try:
    import cv2
    import numpy as np
except Exception:  # pragma: no cover
    cv2 = None
    np = None

try:
    import easyocr
except Exception:  # pragma: no cover
    easyocr = None

# Fallback to Tesseract if EasyOCR unavailable.
try:
    import pytesseract
except Exception:  # pragma: no cover
    pytesseract = None


@dataclass
class ScoreState:
    runs: int
    wickets: int


@dataclass
class CropRegion:
    """A candidate region for scoreboard detection."""
    x: int
    y: int
    w: int
    h: int
    label: str = ""


class ScoreboardDetectionService:
    def __init__(
        self,
        event_bus: EventBus,
        debug_scoreboard: bool = False,
        debug_every_n_frames: int = 10,
        debug_dir: str = "data/debug/scoreboard",
    ) -> None:
        self.event_bus = event_bus
        self.logger = build_logger("scoreboard")
        self.prev_state: ScoreState | None = None
        self.pending_state: ScoreState | None = None
        self.pending_count: int = 0
        self.min_confirm_frames: int = 2
        self.debug_scoreboard = debug_scoreboard
        self.debug_every_n_frames = max(1, debug_every_n_frames)
        self.debug_dir = debug_dir
        if self.debug_scoreboard:
            os.makedirs(self.debug_dir, exist_ok=True)

        # Adaptive region lock: once we find the scoreboard, lock onto it.
        self._locked_region: CropRegion | None = None
        self._lock_counter: int = 0
        self._lock_max: int = settings.scoreboard_lock_frames

        # Initialize EasyOCR reader (lazy, loads models on first use).
        self._ocr_reader = None
        self._ocr_engine = "none"
        if easyocr is not None:
            try:
                self._ocr_reader = easyocr.Reader(
                    ["en"],
                    gpu=settings.scoreboard_use_gpu,
                    verbose=False,
                )
                self._ocr_engine = "easyocr"
                self.logger.info("EasyOCR initialized (gpu=%s)", settings.scoreboard_use_gpu)
            except Exception as exc:
                self.logger.warning("EasyOCR init failed: %s — trying Tesseract fallback", exc)

        if self._ocr_engine == "none" and pytesseract is not None:
            self._ocr_engine = "tesseract"
            self.logger.info("Using Tesseract OCR fallback")

        if self._ocr_engine == "none":
            self.logger.warning("No OCR engine available (install easyocr or pytesseract)")

    def run(self) -> None:
        frame_count = 0
        parsed_count = 0
        score_text_hits = 0
        while not self.event_bus.video_frames.empty():
            frame: VideoFrame = self.event_bus.video_frames.get()
            frame_count += 1
            state, raw_text = self._extract_score_state(
                frame.frame_path,
                frame.timestamp,
                should_debug=(self.debug_scoreboard and frame_count % self.debug_every_n_frames == 0),
            )
            if raw_text:
                score_text_hits += 1
            if state is None:
                continue
            parsed_count += 1
            event = self._detect_event(frame.timestamp, state)
            if event:
                self.event_bus.scoreboard_events.put(event)
                self.logger.info("Detected scoreboard event: %s", event)
        region_info = f"locked={self._locked_region}" if self._locked_region else "no_lock"
        self.logger.info(
            "Scoreboard OCR summary: engine=%s frames=%d text_hits=%d parsed=%d region=%s",
            self._ocr_engine,
            frame_count,
            score_text_hits,
            parsed_count,
            region_info,
        )

    # ------------------------------------------------------------------
    # Candidate region generation
    # ------------------------------------------------------------------

    def _build_candidate_regions(self, img_h: int, img_w: int) -> list[CropRegion]:
        """Generate candidate scoreboard regions across the bottom of the frame.

        Scoreboards in cricket broadcasts are almost always in the bottom 25%
        of the frame. We scan multiple positions to find where the score text is.
        """
        candidates: list[CropRegion] = []

        # If we have a locked region, try it first.
        if self._locked_region is not None:
            candidates.append(self._locked_region)

        # User-configured region (from env / config).
        candidates.append(CropRegion(
            x=settings.scoreboard_x,
            y=settings.scoreboard_y,
            w=settings.scoreboard_w,
            h=settings.scoreboard_h,
            label="user_config",
        ))

        if not settings.scoreboard_auto_detect:
            return candidates

        # Bottom strip parameters.
        bottom_start = int(img_h * 0.75)  # Bottom 25%
        strip_h = img_h - bottom_start

        # --- Bottom-left (most common: Star Sports, Hotstar, Sony) ---
        candidates.append(CropRegion(
            x=0,
            y=bottom_start,
            w=min(int(img_w * 0.35), img_w),
            h=strip_h,
            label="bottom_left_wide",
        ))
        # Narrower bottom-left for compact overlays.
        candidates.append(CropRegion(
            x=0,
            y=int(img_h * 0.82),
            w=min(int(img_w * 0.25), img_w),
            h=img_h - int(img_h * 0.82),
            label="bottom_left_narrow",
        ))

        # --- Bottom-center (some international feeds) ---
        center_x = int(img_w * 0.25)
        center_w = int(img_w * 0.50)
        candidates.append(CropRegion(
            x=center_x,
            y=bottom_start,
            w=center_w,
            h=strip_h,
            label="bottom_center",
        ))

        # --- Bottom-right (rare, but some feeds) ---
        candidates.append(CropRegion(
            x=int(img_w * 0.60),
            y=bottom_start,
            w=img_w - int(img_w * 0.60),
            h=strip_h,
            label="bottom_right",
        ))

        # --- Full bottom strip (broadest fallback) ---
        candidates.append(CropRegion(
            x=0,
            y=bottom_start,
            w=img_w,
            h=strip_h,
            label="full_bottom_strip",
        ))

        return candidates

    # ------------------------------------------------------------------
    # Image preprocessing
    # ------------------------------------------------------------------

    def _preprocess_for_ocr(self, crop) -> list[tuple]:
        """Apply multiple preprocessing variants for robust OCR.

        Returns a list of (processed_image, variant_label) tuples.
        """
        if cv2 is None or np is None:
            return []

        results = []
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

        # Scale up for better OCR on small text.
        scaled = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)

        # Variant 1: CLAHE (Contrast Limited Adaptive Histogram Equalization)
        # Excellent for gradient backgrounds common in broadcast overlays.
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        clahe_img = clahe.apply(scaled)
        results.append((clahe_img, "clahe"))

        # Variant 2: Adaptive threshold (Gaussian) — handles uneven lighting.
        adaptive = cv2.adaptiveThreshold(
            scaled, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 4
        )
        results.append((adaptive, "adaptive_thresh"))

        # Variant 3: Otsu binarization (works well on high-contrast overlays).
        blur = cv2.GaussianBlur(scaled, (3, 3), 0)
        _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        results.append((otsu, "otsu"))

        # Variant 4: Inverted Otsu (for light text on dark background).
        inv_otsu = cv2.bitwise_not(otsu)
        results.append((inv_otsu, "otsu_inv"))

        # Variant 5: Morphological close + CLAHE (fills gaps in characters).
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        morph = cv2.morphologyEx(clahe_img, cv2.MORPH_CLOSE, kernel)
        _, morph_bin = cv2.threshold(morph, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        results.append((morph_bin, "morph_clahe"))

        return results

    # ------------------------------------------------------------------
    # OCR execution
    # ------------------------------------------------------------------

    def _run_ocr(self, processed_img) -> str:
        """Run OCR on a preprocessed image using the best available engine."""
        if self._ocr_engine == "easyocr" and self._ocr_reader is not None:
            return self._run_easyocr(processed_img)
        elif self._ocr_engine == "tesseract":
            return self._run_tesseract(processed_img)
        return ""

    def _run_easyocr(self, img) -> str:
        """Run EasyOCR with digit-only allowlist."""
        try:
            results = self._ocr_reader.readtext(
                img,
                allowlist="0123456789/-",
                detail=0,
                paragraph=False,
            )
            return " ".join(results)
        except Exception as exc:
            self.logger.warning("EasyOCR failed: %s", exc)
            return ""

    def _run_tesseract(self, img) -> str:
        """Fallback: run Tesseract OCR."""
        try:
            text_parts = []
            for psm in (6, 7, 11):
                text_parts.append(
                    pytesseract.image_to_string(
                        img,
                        config=f"--oem 3 --psm {psm} -c tessedit_char_whitelist=0123456789/-",
                    )
                )
            return " ".join(text_parts)
        except Exception as exc:
            self.logger.warning("Tesseract failed: %s", exc)
            return ""

    # ------------------------------------------------------------------
    # Score extraction
    # ------------------------------------------------------------------

    def _extract_score_state(
        self,
        frame_path: str,
        timestamp: float,
        should_debug: bool = False,
    ) -> tuple[ScoreState | None, str]:
        if cv2 is None:
            self.logger.warning("OpenCV unavailable. Scoreboard OCR skipped.")
            return None, ""
        if self._ocr_engine == "none":
            return None, ""

        img = cv2.imread(frame_path)
        if img is None:
            return None, ""

        img_h, img_w = img.shape[:2]
        candidates = self._build_candidate_regions(img_h, img_w)

        best_text = ""
        best_crop = None
        best_processed = None
        best_region: CropRegion | None = None

        for region in candidates:
            x, y, w, h = region.x, region.y, region.w, region.h
            # Clamp to image bounds.
            x = max(0, min(x, img_w - 1))
            y = max(0, min(y, img_h - 1))
            w = min(w, img_w - x)
            h = min(h, img_h - y)

            if w <= 0 or h <= 0:
                continue

            crop = img[y : y + h, x : x + w]
            if crop.size == 0:
                continue

            # Try each preprocessing variant.
            variants = self._preprocess_for_ocr(crop)
            for processed_img, variant_label in variants:
                text = self._run_ocr(processed_img)
                if not text.strip():
                    continue

                score = self._parse_score(text)
                if score:
                    # Found a valid score — lock onto this region.
                    self._locked_region = region
                    self._lock_counter = 0
                    self.logger.info(
                        "Score found in region=%s variant=%s text=%s score=%s",
                        region.label,
                        variant_label,
                        text.strip(),
                        score,
                    )
                    if should_debug:
                        self._write_debug_artifacts(
                            frame_path, crop, processed_img, None, text, timestamp, region
                        )
                    runs, wickets = score
                    return ScoreState(runs=runs, wickets=wickets), text

                # Track best non-scoring text for debug output.
                if not best_text and text.strip():
                    best_text = text
                    best_crop = crop
                    best_processed = processed_img
                    best_region = region

        # No valid score found — update lock counter.
        if self._locked_region is not None:
            self._lock_counter += 1
            if self._lock_counter >= self._lock_max:
                self.logger.info("Releasing locked scoreboard region after %d frames", self._lock_counter)
                self._locked_region = None
                self._lock_counter = 0

        if should_debug and best_crop is not None:
            self._write_debug_artifacts(
                frame_path, best_crop, best_processed, None, best_text, timestamp, best_region
            )

        return None, best_text

    def _parse_score(self, text: str) -> tuple[int, int] | None:
        """Parse score from OCR text.

        Handles formats: 128/3, 128-3, 128 / 3, 128 - 3
        """
        # Clean up common OCR artifacts.
        cleaned = text.replace(",", "").replace(".", "").replace("|", "/")

        for match in re.finditer(r"(\d{1,3})\s*[/\-]\s*(\d{1,2})", cleaned):
            runs = int(match.group(1))
            wickets = int(match.group(2))
            # Reject likely over notations (e.g., 14-20, 34.2 overs).
            if wickets > 10:
                continue
            if runs > 400:
                continue
            # Reject obvious OCR noise: very small runs with high wickets.
            if runs < 5 and wickets > 5:
                continue
            return runs, wickets
        return None

    # ------------------------------------------------------------------
    # Debug artifacts
    # ------------------------------------------------------------------

    def _write_debug_artifacts(
        self,
        frame_path: str,
        crop,
        processed,
        inv_binary,
        text: str,
        timestamp: float,
        region: CropRegion | None = None,
    ) -> None:
        if cv2 is None:
            return
        stem = Path(frame_path).stem
        if crop is not None:
            cv2.imwrite(str(Path(self.debug_dir) / f"{stem}_crop.png"), crop)
        if processed is not None:
            cv2.imwrite(str(Path(self.debug_dir) / f"{stem}_processed.png"), processed)
        if inv_binary is not None:
            cv2.imwrite(str(Path(self.debug_dir) / f"{stem}_inv_binary.png"), inv_binary)

        region_str = ""
        if region:
            region_str = f"region=({region.label} x={region.x},y={region.y},w={region.w},h={region.h})"

        with open(Path(self.debug_dir) / f"{stem}.txt", "w", encoding="utf-8") as f:
            f.write(f"timestamp={timestamp:.2f}\n")
            f.write(f"ocr_engine={self._ocr_engine}\n")
            f.write(f"{region_str}\n")
            f.write(f"locked_region={self._locked_region}\n")
            f.write("ocr_text:\n")
            f.write(text)

    # ------------------------------------------------------------------
    # Event detection (score change tracking)
    # ------------------------------------------------------------------

    def _detect_event(self, timestamp: float, current: ScoreState) -> DetectedEvent | None:
        stable = self._stabilize_state(current)
        if stable is None:
            return None
        current = stable

        if self.prev_state is None:
            self.prev_state = current
            return None

        run_delta = current.runs - self.prev_state.runs
        wicket_delta = current.wickets - self.prev_state.wickets

        # Guard against OCR glitches: impossible jumps are ignored.
        if wicket_delta < 0 or wicket_delta > 1:
            self.logger.info("Ignored noisy scoreboard wicket delta=%d at ts=%.2f", wicket_delta, timestamp)
            return None
        if run_delta < 0 or run_delta > 6:
            self.logger.info("Ignored noisy scoreboard run delta=%d at ts=%.2f", run_delta, timestamp)
            return None

        self.prev_state = current

        if wicket_delta > 0:
            return DetectedEvent(
                event_type=EventType.WICKET,
                confidence=0.95,
                timestamp=timestamp,
                source="scoreboard",
                meta={"wicket_delta": wicket_delta},
            )
        if run_delta == 6:
            return DetectedEvent(
                event_type=EventType.SIX,
                confidence=0.95,
                timestamp=timestamp,
                source="scoreboard",
                meta={"run_delta": run_delta},
            )
        if run_delta == 4:
            return DetectedEvent(
                event_type=EventType.FOUR,
                confidence=0.95,
                timestamp=timestamp,
                source="scoreboard",
                meta={"run_delta": run_delta},
            )
        return None

    def _stabilize_state(self, current: ScoreState) -> ScoreState | None:
        if self.pending_state is None:
            self.pending_state = current
            self.pending_count = 1
            return None
        if (
            current.runs == self.pending_state.runs
            and current.wickets == self.pending_state.wickets
        ):
            self.pending_count += 1
        else:
            self.pending_state = current
            self.pending_count = 1
            return None
        if self.pending_count >= self.min_confirm_frames:
            return self.pending_state
        return None
