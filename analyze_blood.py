"""
analyze_blood.py
================
Production-ready blood-cell detection module for MedAssist AI.

Uses a trained YOLOv8 model to detect and count:
  - RBC   (Red Blood Cells)
  - WBC   (White Blood Cells)
  - Platelets

Public API
----------
    from analyze_blood import BloodAnalyzer

    analyzer = BloodAnalyzer("weights/best.pt")
    result   = analyzer.analyze("path/to/smear.jpg")

    # result is a BloodAnalysisResult dataclass:
    # {
    #     "rbc_count":       int,
    #     "wbc_count":       int,
    #     "platelet_count":  int,
    #     "avg_confidence":  float,          # mean confidence across all detections
    #     "total_cells":     int,
    #     "per_class_confidence": {          # mean confidence per class
    #         "RBC": float, "WBC": float, "Platelet": float
    #     },
    #     "inference_time_ms": float,
    #     "image_path":      str,
    #     "model_path":      str,
    # }

Integration point (FastAPI)
---------------------------
    @app.post("/api/v1/blood-smear/analyze")
    async def blood_smear_endpoint(file: UploadFile):
        tmp = save_upload(file)
        return analyzer.analyze(tmp).to_dict()
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Class map — must match the label order used during YOLOv8 training.
# Override via BloodAnalyzer(class_map={...}) if your training used different
# names or indices.
# ---------------------------------------------------------------------------
DEFAULT_CLASS_MAP: Dict[int, str] = {
    0: "RBC",
    1: "WBC",
    2: "Platelet",
}


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class BloodAnalysisResult:
    """Structured output of a single blood-smear analysis run."""

    rbc_count: int
    wbc_count: int
    platelet_count: int
    avg_confidence: float                        # mean confidence, all detections
    total_cells: int
    per_class_confidence: Dict[str, float]       # mean confidence per class
    inference_time_ms: float
    image_path: str
    model_path: str
    raw_detections: int = field(repr=False)      # total boxes before NMS (debug)

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """
        Returns the minimal contract expected by the Streamlit dashboard
        and FastAPI response schema.
        """
        return {
            "rbc_count":            self.rbc_count,
            "wbc_count":            self.wbc_count,
            "platelet_count":       self.platelet_count,
            "avg_confidence":       round(self.avg_confidence, 4),
            "total_cells":          self.total_cells,
            "per_class_confidence": {
                k: round(v, 4) for k, v in self.per_class_confidence.items()
            },
            "inference_time_ms":    round(self.inference_time_ms, 2),
            "image_path":           self.image_path,
            "model_path":           self.model_path,
        }

    def summary(self) -> str:
        """Human-readable one-liner for logging / console output."""
        return (
            f"RBC={self.rbc_count}  WBC={self.wbc_count}  "
            f"Platelets={self.platelet_count}  "
            f"AvgConf={self.avg_confidence:.3f}  "
            f"Time={self.inference_time_ms:.1f}ms"
        )


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class BloodAnalysisError(RuntimeError):
    """Raised when analysis cannot be completed."""


class ModelLoadError(BloodAnalysisError):
    """Raised when the YOLO weights file cannot be loaded."""


class InvalidImageError(BloodAnalysisError):
    """Raised when the supplied image path is unreadable or unsupported."""


# ---------------------------------------------------------------------------
# Analyzer
# ---------------------------------------------------------------------------

class BloodAnalyzer:
    """
    Wraps a trained YOLOv8 model for blood-cell detection.

    Parameters
    ----------
    model_path : str | Path
        Path to the YOLOv8 weights file (e.g. ``weights/best.pt``).
    confidence_threshold : float
        Minimum detection confidence to accept (default: 0.25).
    iou_threshold : float
        IoU threshold for non-maximum suppression (default: 0.45).
    device : str
        Inference device: ``"cpu"``, ``"cuda"``, ``"cuda:0"``, ``"mps"``, etc.
        Pass ``""`` (empty string) to let Ultralytics auto-select.
    class_map : dict[int, str] | None
        Maps class index → label name.  Defaults to ``DEFAULT_CLASS_MAP``.
        Must include entries for RBC, WBC, and Platelet (exact spelling matters).
    img_size : int
        Inference image size (pixels).  Should match training resolution.

    Raises
    ------
    ModelLoadError
        If the weights file does not exist or cannot be loaded.
    """

    # Canonical names used internally — independent of class_map values.
    _RBC_KEY      = "RBC"
    _WBC_KEY      = "WBC"
    _PLATELET_KEY = "Platelet"

    def __init__(
        self,
        model_path: str | Path,
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        device: str = "",
        class_map: Optional[Dict[int, str]] = None,
        img_size: int = 640,
    ) -> None:
        self._model_path          = Path(model_path)
        self._confidence_threshold = confidence_threshold
        self._iou_threshold        = iou_threshold
        self._device               = device
        self._class_map            = class_map or DEFAULT_CLASS_MAP
        self._img_size             = img_size
        self._model                = None   # lazy-loaded on first call

        self._validate_class_map()
        self._load_model()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def analyze(self, image_path: str | Path) -> BloodAnalysisResult:
        """
        Run inference on a single blood-smear image.

        Parameters
        ----------
        image_path : str | Path
            Absolute or relative path to the image file.
            Supported formats: JPEG, PNG, BMP, TIFF (any format PIL can open).

        Returns
        -------
        BloodAnalysisResult
            Dataclass with counts, confidences, and timing.

        Raises
        ------
        InvalidImageError
            If the file does not exist or cannot be decoded.
        BloodAnalysisError
            If inference fails for any other reason.
        """
        image_path = Path(image_path)
        self._validate_image(image_path)

        logger.info("Running inference on: %s", image_path)

        try:
            t0      = time.perf_counter()
            results = self._model.predict(
                source=str(image_path),
                conf=self._confidence_threshold,
                iou=self._iou_threshold,
                imgsz=self._img_size,
                device=self._device,
                verbose=False,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1_000
        except Exception as exc:
            raise BloodAnalysisError(
                f"YOLO inference failed on '{image_path}': {exc}"
            ) from exc

        analysis = self._parse_results(results, image_path, elapsed_ms)
        logger.info("Result: %s", analysis.summary())
        return analysis

    def analyze_bytes(self, image_bytes: bytes, filename: str = "upload.jpg") -> BloodAnalysisResult:
        """
        Convenience wrapper that accepts raw bytes (e.g. from a FastAPI UploadFile).

        Writes to a temporary file, runs analysis, then cleans up.
        """
        import tempfile

        suffix = Path(filename).suffix or ".jpg"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(image_bytes)
            tmp_path = Path(tmp.name)

        try:
            return self.analyze(tmp_path)
        finally:
            tmp_path.unlink(missing_ok=True)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_model(self) -> None:
        """Load YOLOv8 weights.  Fails fast with a clear error."""
        if not self._model_path.exists():
            raise ModelLoadError(
                f"Model weights not found: '{self._model_path}'. "
                "Ensure the path points to a valid YOLOv8 .pt file."
            )
        try:
            from ultralytics import YOLO          # imported here so the module
            self._model = YOLO(str(self._model_path))  # can be imported without
            logger.info("YOLOv8 model loaded from: %s", self._model_path)  # ultralytics installed
        except ImportError as exc:
            raise ModelLoadError(
                "ultralytics is not installed. Run: pip install ultralytics"
            ) from exc
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to load YOLOv8 weights from '{self._model_path}': {exc}"
            ) from exc

    def _validate_class_map(self) -> None:
        """Ensure the class map contains all required cell types."""
        labels = set(self._class_map.values())
        required = {self._RBC_KEY, self._WBC_KEY, self._PLATELET_KEY}
        missing  = required - labels
        if missing:
            raise ValueError(
                f"class_map is missing required labels: {missing}. "
                f"Provided labels: {labels}"
            )

    @staticmethod
    def _validate_image(image_path: Path) -> None:
        if not image_path.exists():
            raise InvalidImageError(f"Image file not found: '{image_path}'")
        if not image_path.is_file():
            raise InvalidImageError(f"Path is not a file: '{image_path}'")
        suffix = image_path.suffix.lower()
        supported = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
        if suffix not in supported:
            raise InvalidImageError(
                f"Unsupported image format '{suffix}'. Supported: {supported}"
            )

    def _parse_results(
        self,
        results: list,
        image_path: Path,
        elapsed_ms: float,
    ) -> BloodAnalysisResult:
        """
        Extract counts and confidences from ultralytics Results objects.

        ``results`` is a list with one element per input image.
        Each element exposes:
            .boxes.cls   — tensor of class indices
            .boxes.conf  — tensor of confidence scores
        """
        # Ultralytics returns a list; we passed one image → index 0.
        result = results[0]

        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            logger.warning("No detections found in '%s'.", image_path)
            return BloodAnalysisResult(
                rbc_count=0,
                wbc_count=0,
                platelet_count=0,
                avg_confidence=0.0,
                total_cells=0,
                per_class_confidence={
                    self._RBC_KEY:      0.0,
                    self._WBC_KEY:      0.0,
                    self._PLATELET_KEY: 0.0,
                },
                inference_time_ms=elapsed_ms,
                image_path=str(image_path),
                model_path=str(self._model_path),
                raw_detections=0,
            )

        # Convert tensors to plain Python types (CPU numpy arrays).
        cls_indices  = boxes.cls.cpu().numpy().astype(int)    # shape: (N,)
        confidences  = boxes.conf.cpu().numpy().astype(float) # shape: (N,)

        # Reverse-map index → canonical label using class_map.
        # Build a fast index-to-canonical lookup.
        label_for = {
            idx: label
            for idx, label in self._class_map.items()
        }

        counts: Dict[str, int]        = {self._RBC_KEY: 0, self._WBC_KEY: 0, self._PLATELET_KEY: 0}
        conf_accum: Dict[str, list]   = {self._RBC_KEY: [], self._WBC_KEY: [], self._PLATELET_KEY: []}

        for cls_idx, conf in zip(cls_indices, confidences):
            label = label_for.get(int(cls_idx))
            if label is None:
                logger.debug("Unknown class index %d — skipped.", cls_idx)
                continue
            if label not in counts:
                # Class exists in class_map but is not one of the three expected.
                logger.debug("Unexpected label '%s' — skipped.", label)
                continue
            counts[label]      += 1
            conf_accum[label].append(conf)

        # Per-class mean confidence (0.0 if class was never detected).
        per_class_conf: Dict[str, float] = {
            cls: float(np.mean(vals)) if vals else 0.0
            for cls, vals in conf_accum.items()
        }

        # Global mean confidence across all accepted detections.
        all_confs = [c for vals in conf_accum.values() for c in vals]
        avg_conf  = float(np.mean(all_confs)) if all_confs else 0.0

        total = sum(counts.values())

        return BloodAnalysisResult(
            rbc_count=counts[self._RBC_KEY],
            wbc_count=counts[self._WBC_KEY],
            platelet_count=counts[self._PLATELET_KEY],
            avg_confidence=avg_conf,
            total_cells=total,
            per_class_confidence=per_class_conf,
            inference_time_ms=elapsed_ms,
            image_path=str(image_path),
            model_path=str(self._model_path),
            raw_detections=len(cls_indices),
        )


# ---------------------------------------------------------------------------
# Singleton factory  (optional — avoids reloading weights on every request)
# ---------------------------------------------------------------------------

_analyzer_instance: Optional[BloodAnalyzer] = None


def get_analyzer(
    model_path: str | Path,
    confidence_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    device: str = "",
    class_map: Optional[Dict[int, str]] = None,
    img_size: int = 640,
) -> BloodAnalyzer:
    """
    Return a module-level singleton BloodAnalyzer.

    The model is loaded once; subsequent calls with the same model_path
    return the cached instance.  If model_path changes, the singleton is
    recreated.

    Usage (e.g. in FastAPI lifespan or Streamlit session):
        analyzer = get_analyzer("weights/best.pt")
        result   = analyzer.analyze("smear.jpg")
    """
    global _analyzer_instance
    if (
        _analyzer_instance is None
        or str(_analyzer_instance._model_path) != str(model_path)
    ):
        _analyzer_instance = BloodAnalyzer(
            model_path=model_path,
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
            device=device,
            class_map=class_map,
            img_size=img_size,
        )
    return _analyzer_instance


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def _cli() -> None:
    """
    Quick smoke-test from the command line:
        python analyze_blood.py weights/best.pt path/to/smear.jpg
    """
    import json
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )

    if len(sys.argv) < 3:
        print(
            "Usage: python analyze_blood.py <model_path> <image_path> "
            "[confidence_threshold] [iou_threshold]",
            file=sys.stderr,
        )
        sys.exit(1)

    model_path   = sys.argv[1]
    image_path   = sys.argv[2]
    conf_thresh  = float(sys.argv[3]) if len(sys.argv) > 3 else 0.25
    iou_thresh   = float(sys.argv[4]) if len(sys.argv) > 4 else 0.45

    try:
        analyzer = BloodAnalyzer(
            model_path=model_path,
            confidence_threshold=conf_thresh,
            iou_threshold=iou_thresh,
        )
        result = analyzer.analyze(image_path)
        print(json.dumps(result.to_dict(), indent=2))
    except BloodAnalysisError as exc:
        logger.error("Analysis failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    _cli()