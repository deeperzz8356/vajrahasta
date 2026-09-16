from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from ultralytics import YOLO


@dataclass(frozen=True)
class MaterialProfile:
    density_g_cm3: float
    friction: float
    fragility: float


@dataclass
class TrackHistory:
    values: deque


class Vajrahasta3DTrackingEngine:
    """YOLO segmentation, ByteTrack persistence, depth geometry, and grip reasoning."""

    MATERIALS = {
        "bottle": MaterialProfile(1.1, 0.40, 0.40),
        "cup": MaterialProfile(2.3, 0.30, 0.85),
        "glass": MaterialProfile(2.5, 0.25, 0.95),
        "phone": MaterialProfile(1.8, 0.35, 0.75),
        "default": MaterialProfile(1.2, 0.35, 0.50),
    }

    VEHICLE_OVERRIDES = {"bus", "truck", "train"}

    def __init__(
        self,
        detector_path: str = "yolo11n-seg.pt",
        depth_model_name: str = "depth-anything/Depth-Anything-V2-Small-hf",
        camera_matrix: Optional[Tuple[float, float, float, float]] = None,
        history_size: int = 10,
        device: Optional[str] = None,
    ) -> None:
        self.detector = YOLO(detector_path)
        self.depth_processor = AutoImageProcessor.from_pretrained(depth_model_name)
        self.depth_model = AutoModelForDepthEstimation.from_pretrained(
            depth_model_name
        )

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.depth_model.to(self.device).eval()

        self.fx, self.fy, self.cx, self.cy = camera_matrix or (
            600.0,
            600.0,
            320.0,
            240.0,
        )
        self.history_size = history_size
        self.track_histories: Dict[int, TrackHistory] = {}
        self.previous_time = time.perf_counter()
        self.fps = 0.0

    @staticmethod
    def _clamp(value: float, minimum: float, maximum: float) -> float:
        return float(max(minimum, min(maximum, value)))

    def _estimate_depth_map(self, frame: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        inputs = self.depth_processor(images=rgb, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}

        with torch.inference_mode():
            output = self.depth_model(**inputs)
            predicted = output.predicted_depth

        depth = torch.nn.functional.interpolate(
            predicted.unsqueeze(1),
            size=frame.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()

        depth = depth.detach().float().cpu().numpy()
        low, high = np.percentile(depth, [2.0, 98.0])

        if high <= low:
            return np.full(frame.shape[:2], 0.5, dtype=np.float32)

        return np.clip((depth - low) / (high - low), 0.0, 1.0).astype(
            np.float32
        )

    def _metric_distance(
        self,
        normalized_inverse_depth: np.ndarray,
        mask: np.ndarray,
    ) -> float:
        pixels = normalized_inverse_depth[mask]
        pixels = pixels[np.isfinite(pixels)]

        if pixels.size == 0:
            normalized_value = 0.5
        else:
            normalized_value = float(np.median(pixels))

        # Higher inverse-depth values represent objects closer to the camera.
        distance = 1.20 - normalized_value * (1.20 - 0.15)
        return self._clamp(distance, 0.15, 1.20)

    def _mask_for_detection(
        self,
        result: Any,
        index: int,
        frame_shape: Tuple[int, int, int],
    ) -> np.ndarray:
        height, width = frame_shape[:2]

        if result.masks is None:
            return np.ones((height, width), dtype=bool)

        mask = result.masks.data[index].detach().cpu().numpy()
        mask = (mask > 0.5).astype(np.uint8)
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        return mask.astype(bool)

    def _class_name(self, result: Any, index: int) -> str:
        class_id = int(result.boxes.cls[index].item())
        names = result.names

        if isinstance(names, dict):
            return str(names.get(class_id, "default")).lower()

        return str(names[class_id]).lower()

    def _profile_for(self, class_label: str) -> Tuple[str, MaterialProfile]:
        if class_label in self.VEHICLE_OVERRIDES:
            class_label = "bottle"

        profile = self.MATERIALS.get(class_label, self.MATERIALS["default"])
        material = class_label if class_label in self.MATERIALS else "default"
        return material, profile

    def _append_history(self, track_id: int, metrics: Dict[str, float]) -> Dict[str, float]:
        history = self.track_histories.setdefault(
            track_id,
            TrackHistory(deque(maxlen=self.history_size)),
        )
        history.values.append(metrics)

        keys = metrics.keys()
        return {
            key: float(np.mean([sample[key] for sample in history.values]))
            for key in keys
        }

    def _physical_estimation(
        self,
        class_label: str,
        width_cm: float,
        height_cm: float,
    ) -> Tuple[str, MaterialProfile, float, float]:
        material, profile = self._profile_for(class_label)

        radius_cm = width_cm / 2.0
        volume_cm3 = np.pi * radius_cm * radius_cm * height_cm

        mass_kg = (volume_cm3 * profile.density_g_cm3 * 0.5) / 1000.0
        weight_n = mass_kg * 9.81

        return material, profile, float(mass_kg), float(weight_n)

    @staticmethod
    def _grip_pattern(aperture_cm: float, fragility: float) -> str:
        if aperture_cm < 3.0:
            return "PRECISION_PINCH"
        if aperture_cm <= 6.5:
            return "TRIPOD_GRIP" if fragility > 0.70 else "SPHERICAL_GRIP"
        return "POWER_GRIP"

    def process_frame(self, frame: np.ndarray) -> Dict[str, Any]:
        if frame is None or frame.size == 0:
            raise ValueError("A valid video frame is required.")

        current_time = time.perf_counter()
        elapsed = current_time - self.previous_time
        self.previous_time = current_time

        instantaneous_fps = 1.0 / elapsed if elapsed > 0 else 0.0
        self.fps = (
            instantaneous_fps
            if self.fps == 0.0
            else self.fps * 0.9 + instantaneous_fps * 0.1
        )

        depth_map = self._estimate_depth_map(frame)

        tracked = self.detector.track(
            source=frame,
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False,
        )[0]

        active_tracks = []

        if tracked.boxes is None or tracked.boxes.id is None:
            return {
                "timestamp": float(time.time()),
                "fps": float(self.fps),
                "active_tracks": [],
            }

        track_ids = tracked.boxes.id.int().cpu().tolist()

        for index, track_id in enumerate(track_ids):
            track_id = int(track_id)
            class_label = self._class_name(tracked, index)
            confidence = float(tracked.boxes.conf[index].item())

            x1, y1, x2, y2 = tracked.boxes.xyxy[index].cpu().tolist()
            width_px = max(1.0, float(x2 - x1))
            height_px = max(1.0, float(y2 - y1))

            mask = self._mask_for_detection(tracked, index, frame.shape)
            distance_m = self._metric_distance(depth_map, mask)
            distance_cm = distance_m * 100.0

            width_cm = self._clamp(
                (width_px * distance_cm) / self.fx,
                1.5,
                11.5,
            )
            height_cm = self._clamp(
                (height_px * distance_cm) / self.fy,
                3.0,
                30.0,
            )
            aperture_cm = width_cm * 1.15

            material, profile, mass_kg, weight_n = self._physical_estimation(
                class_label,
                width_cm,
                height_cm,
            )

            smoothed = self._append_history(
                track_id,
                {
                    "distance_m": distance_m,
                    "width_cm": width_cm,
                    "height_cm": height_cm,
                    "aperture_cm": aperture_cm,
                    "mass_kg": mass_kg,
                    "weight_n": weight_n,
                },
            )

            required_force_n = smoothed["weight_n"] / max(profile.friction, 1e-6)
            liftable = smoothed["mass_kg"] <= 2.0 and required_force_n <= 15.0

            active_tracks.append(
                {
                    "track_id": track_id,
                    "class_label": "bottle"
                    if class_label in self.VEHICLE_OVERRIDES
                    else class_label,
                    "confidence": float(confidence),
                    "spatial_3d": {
                        "distance_meters": float(smoothed["distance_m"]),
                        "width_cm": float(smoothed["width_cm"]),
                        "height_cm": float(smoothed["height_cm"]),
                        "target_aperture_cm": float(smoothed["aperture_cm"]),
                    },
                    "physical_estimation": {
                        "material": material,
                        "estimated_mass_kg": float(smoothed["mass_kg"]),
                        "estimated_weight_n": float(smoothed["weight_n"]),
                        "fragility_score": float(profile.fragility),
                    },
                    "actuation_target": {
                        "liftable": bool(liftable),
                        "reason": "OK"
                        if liftable
                        else "EXCEEDS_PAYLOAD_OR_FORCE_LIMIT",
                        "recommended_grip": self._grip_pattern(
                            smoothed["aperture_cm"],
                            profile.fragility,
                        ),
                        "required_force_n": float(required_force_n),
                        "clamped_max_force_n": float(
                            min(required_force_n, 15.0)
                        ),
                    },
                }
            )

        return {
            "timestamp": float(time.time()),
            "fps": float(self.fps),
            "active_tracks": active_tracks,
        }


def main() -> None:
    engine = Vajrahasta3DTrackingEngine()
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise RuntimeError("Unable to open camera.")

    try:
        while True:
            success, frame = camera.read()
            if not success:
                break

            payload = engine.process_frame(frame)
            print(json.dumps(payload, separators=(",", ":")))

            cv2.imshow("Vajrahasta 3D Tracking", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()