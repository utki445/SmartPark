"""
Smart Park — Learned per-vehicle compliance attributes.

Predicts three binary attributes for each detected two-wheeler, using only the
geometry of the detections themselves:

    angle_status     proper | wrong_angle
    position_status  inside | outside
    clutter_status   no     | yes

The overall status is then DERIVED as the logical OR of the three. That
relationship holds exactly on all 1,114 annotated instances and is therefore a
stated rule, not something the model learns.

Why this exists alongside the geometric checker:
the geometric rules are evaluated against polygons an operator draws for one
specific camera view, and they have no defined behaviour when that
configuration is missing or was drawn on a different view. This stage needs no
per-camera configuration at all -- every feature is computed from the detected
instances and their neighbours.

MEASURED RELIABILITY (five-fold cross-validation grouped by image, on
yolov8s-seg output at conf 0.25 with mask orientation -- see
data/cvat/seg_orientation.json):

    position_status   macro-F1 0.789   trivial 0.447   -> usable
    clutter_status    macro-F1 0.600   trivial 0.386   -> weak
    angle_status      macro-F1 0.596   trivial 0.392   -> weak but informative

Only position_status is reliable enough to act on. The other two are surfaced
with their confidence so an operator can see them, but they must not be
presented as dependable findings.

Why clutter is weak, and what fixed part of it: the feature needs a
near-complete view of a vehicle's neighbours. With yolov8m at 78% recall it
scored 0.538; a control run on ground-truth boxes scored 0.950, isolating
missed detections -- not loss of shape detail -- as the cause. Switching to
yolov8n raised recall to 0.804 and clutter to 0.610, confirming the mechanism.
Lowering the threshold further keeps raising recall but not clutter (0.627 at
conf 0.20, 0.623 at 0.15), because the extra false boxes corrupt the
neighbourhood as much as the missing ones did.

Why angle is weak: an axis-aligned box cannot represent orientation. The same
features computed from the annotated polygons reach 0.593 against 0.519 from
boxes, so this ceiling is the box representation itself and would need an
oriented or segmentation detector to lift.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger("smart_park")

from config.settings import (MODELS_DIR, ViolationType, VEHICLE_CONFIDENCE,
                             FALLBACK_VEHICLE_MODEL)
from compliance.instance_features import (instance_geometry, N_FEATURES,
                                          N_FEATURES_WITH_BOX_ANGLE)

MODEL_PATH = MODELS_DIR / "attribute_classifier.pt"

# Attributes the system will raise a violation for. position_status is the
# only one whose cross-validated performance supports acting on it; the others
# are reported for information. Widen this only when the evidence changes.
ACTIONABLE = {"position_status"}

# Maps an attribute firing to the violation type already used by the rest of
# the system, so learned findings flow through the existing database and
# dashboard without a schema change.
VIOLATION_FOR = {
    "position_status": ViolationType.OUT_OF_SLOT,
    "angle_status": ViolationType.MISALIGNED,
    "clutter_status": ViolationType.DOUBLE_PARKED,
}


class AttributeClassifier:
    """Loads the persisted model and scores detections. Degrades quietly."""

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path else MODEL_PATH
        self.ready = False
        self.mismatch = None
        self.include_box_angle = False
        self.uses_mask_orientation = False
        self._mean = self._std = None
        self._heads = {}
        self.attrs = {}
        self.meta = {}
        self._load()

    def _load(self):
        if not self.path.exists():
            logger.warning(
                f"Attribute classifier not found at {self.path}. Learned "
                f"compliance is disabled; run scripts/train_attribute_model.py "
                f"to enable it."
            )
            return
        try:
            import torch
            ck = torch.load(self.path, map_location="cpu", weights_only=False)
            self._mean = np.asarray(ck["mean"], np.float32)
            self._std = np.asarray(ck["std"], np.float32)
            self.attrs = ck["attrs"]
            self._heads = {k: (np.asarray(v["w"], np.float32).reshape(-1), float(v["b"]))
                           for k, v in ck["heads"].items()}
            self.meta = {k: ck.get(k) for k in
                         ("n_train", "detector_used_for_training", "conf",
                          "version", "uses_mask_orientation")}
            # Read the feature configuration off the checkpoint rather than
            # assuming it: the number of columns in the fitted scaler is
            # authoritative.
            n_feat = int(self._mean.shape[0])
            self.include_box_angle = (n_feat == N_FEATURES_WITH_BOX_ANGLE)
            self.uses_mask_orientation = bool(ck.get("uses_mask_orientation", False))
            if n_feat not in (N_FEATURES, N_FEATURES_WITH_BOX_ANGLE):
                raise ValueError(
                    f"checkpoint has {n_feat} features, expected "
                    f"{N_FEATURES} or {N_FEATURES_WITH_BOX_ANGLE}")
            self.ready = True
            logger.info(f"Loaded attribute classifier: {self.path.name} "
                        f"(trained on {ck.get('n_train')} instances)")
            self._check_serving_matches_training(ck)
        except Exception as e:                      # keep the app serving
            logger.error(f"Could not load attribute classifier: {e}")
            self.ready = False

    def _check_serving_matches_training(self, ck):
        """Warn if the detector or threshold in use differs from training.

        The features are raw detector-box geometry, so a different detector or
        confidence threshold produces a different box distribution and the
        fitted coefficients no longer apply. This was a live defect once: the
        model was fitted at conf 0.25 while the server ran at 0.5.
        """
        self.mismatch = None
        trained_on = str(ck.get("detector_used_for_training") or "")
        trained_conf = ck.get("conf")
        problems = []
        if trained_on and Path(trained_on).name != Path(FALLBACK_VEHICLE_MODEL).name:
            problems.append(f"detector: trained on {Path(trained_on).name}, "
                            f"serving {Path(FALLBACK_VEHICLE_MODEL).name}")
        if trained_conf is not None and abs(float(trained_conf) - VEHICLE_CONFIDENCE) > 1e-6:
            problems.append(f"confidence: trained at {trained_conf}, "
                            f"serving {VEHICLE_CONFIDENCE}")
        if problems:
            self.mismatch = "; ".join(problems)
            logger.warning(
                f"Attribute classifier train/serve mismatch -- {self.mismatch}. "
                f"Predictions are unreliable until the model is retrained with "
                f"scripts/train_attribute_model.py using the serving settings."
            )

    def predict(self, detections: List[Dict], image_shape) -> List[Dict]:
        """Return one prediction dict per detection, in the same order.

        Each entry carries every attribute with its probability, the derived
        status, and which attributes are considered actionable.
        """
        if not self.ready or not detections:
            return []
        H, W = image_shape[:2]
        # Mask orientation is used only if the saved model was fitted with it,
        # so a checkpoint and a detector can never be paired inconsistently.
        angles = ([d.get("mask_orientation") for d in detections]
                  if self.uses_mask_orientation else None)
        if self.uses_mask_orientation and all(a is None for a in angles):
            logger.warning(
                "Attribute classifier expects mask orientation but no "
                "detection supplied one; falling back to the box proxy, which "
                "it was not fitted on. Serve a segmentation checkpoint "
                "(STOCK_VEHICLE_MODEL) or retrain without --seg."
            )
        F = instance_geometry([d["bbox"] for d in detections], W, H,
                              angles=angles,
                              include_box_angle=self.include_box_angle)
        Z = (F - self._mean) / self._std

        out = []
        for i in range(len(detections)):
            attrs, fired = {}, []
            for name, (neg, pos) in self.attrs.items():
                w, b = self._heads[name]
                p = float(1.0 / (1.0 + np.exp(-(float(np.dot(Z[i], w)) + b))))
                hit = p >= 0.5
                attrs[name] = {
                    "value": pos if hit else neg,
                    "probability": round(p, 3),
                    "actionable": name in ACTIONABLE,
                }
                if hit:
                    fired.append(name)
            actionable_fired = [f for f in fired if f in ACTIONABLE]
            out.append({
                "attributes": attrs,
                # Derived from ALL three, matching the annotated relationship.
                "parking_status": "violation" if fired else "proper",
                # Reported separately: only attributes with evidence behind
                # them become violations in the database.
                "actionable_violation": bool(actionable_fired),
                "violation_types": [VIOLATION_FOR[f] for f in actionable_fired],
                "fired": fired,
            })
        return out

    def summary(self) -> Dict:
        return {
            "available": self.ready,
            "path": str(self.path),
            "train_serve_mismatch": getattr(self, "mismatch", None),
            "actionable_attributes": sorted(ACTIONABLE),
            "trained_on_instances": self.meta.get("n_train"),
            "reliability_note": (
                "Cross-validated macro-F1 on yolov8s-seg output with mask "
                "orientation: position_status 0.789, clutter_status 0.600, "
                "angle_status 0.596 (trivial baselines 0.447 / 0.386 / 0.392). "
                "Only position_status is treated as actionable; angle_status "
                "is now informative rather than noise (0.596 against 0.519 "
                "from the box proxy) but is still too weak to act on."
            ),
        }
