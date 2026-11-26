import os
import asyncio
import zipfile
import json
import time
import base64
import gc
import numpy as np
import cv2
from typing import Dict, Any, Optional, List
from dotenv import load_dotenv
from fastapi import HTTPException
from models import ModalityResult, ClassProbability
from fuzzy_engine import fuzzy_engine

load_dotenv()

# Critical for Keras 2 compatibility with ConvNeXt
os.environ["TF_USE_LEGACY_KERAS"] = "1"
# Disable costly GPU deallocation/reallocation stalls
os.environ["TF_ENABLE_GPU_GARBAGE_COLLECTION"] = "false"
import tf_keras
import tensorflow as tf
import logging
tf.get_logger().setLevel(logging.ERROR)

# Allocate GPU memory on demand instead of grabbing most of the card up front
# (a 6 GB RTX 3050 can't hold the ~8.5 GB ensemble anyway; models are loaded one
# at a time and unloaded in predict_rgb_model). Must run before any GPU op.
try:
    for _gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(_gpu, True)
        print(f"GPU memory growth enabled for: {_gpu.name}")
except Exception as _exc:
    print(f"Could not enable GPU memory growth: {_exc}")

import keras_cv_attention_models

def get_model_id(modality: str) -> Optional[str]:
    if modality == "rgb":
        return "local_ensemble"
    if modality == "microscopic":
        return "local_microscopic_ensemble" if available_microscopic_models() else None
    if modality == "capacitive":
        return "local_rf" if load_capacitive_model() is not None else None
    return None

# Constants
IMG_SIZE = 384
CLASSES = ['magnetite', 'hematite', 'chalcopyrite', 'bornite', 'pyrite']
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
MODELS_DIR = os.path.join(os.path.dirname(__file__), "models_weights")

# Capacitive modality: local RandomForest trained on the 7D sensor feature vector
# (feature order matches the training data: c_min, c_max, c_avg, c_span, c_std, f_min, f_max)
CAPACITIVE_MODEL_PATH = os.path.join(MODELS_DIR, "ore_rf_model.joblib")
CAPACITIVE_FEATURES = ["c_min", "c_max", "c_avg", "c_span", "c_std", "f_min", "f_max"]
# Test-set metrics reported by the training run (rf/metrics/metrics_summary.csv / classification_report.csv)
CAPACITIVE_METRICS = {"accuracy": 0.90, "precision": 0.9049, "recall": 0.90, "f1": 0.9013}

# Custom layer required for ConvNeXt
class LayerScale(tf_keras.layers.Layer):
    def __init__(self, init_values=1e-6, projection_dim=None, **kwargs):
        super().__init__(**kwargs)
        self.init_values = init_values
        self.projection_dim = projection_dim

    def build(self, input_shape):
        self.gamma = self.add_weight(
            name="gamma",
            shape=(input_shape[-1],),
            initializer=tf_keras.initializers.Constant(self.init_values),
            trainable=True,
        )

    def call(self, x):
        return x * self.gamma
        
    def get_config(self):
        config = super().get_config()
        config.update({
            "init_values": self.init_values,
            "projection_dim": self.projection_dim
        })
        return config

# Cache for local models in RAM
CAPACITIVE_MODEL = None


def load_capacitive_model():
    """Loads the local RandomForest capacitive model (7D feature vector -> 5 ore classes)."""
    global CAPACITIVE_MODEL
    if CAPACITIVE_MODEL is not None:
        return CAPACITIVE_MODEL

    if not os.path.exists(CAPACITIVE_MODEL_PATH):
        print(f"Warning: Capacitive model not found at {CAPACITIVE_MODEL_PATH}")
        return None

    try:
        import joblib
        CAPACITIVE_MODEL = joblib.load(CAPACITIVE_MODEL_PATH)
        print("Capacitive RandomForest model loaded!")
    except Exception as e:
        print(f"Failed to load capacitive model: {e}")
        CAPACITIVE_MODEL = None
    return CAPACITIVE_MODEL


def extract_capacitance_features(sensor_payload: Dict[str, Any]) -> List[float]:
    """
    Extracts the 7D feature vector from a Pi /capacitance reading.

    Accepted shapes (optionally nested one level under "data" / "reading" / "result"):
      - {"features": [c_min, c_max, c_avg, c_span, c_std, f_min, f_max]}  (or "feature_vector" / "features_7d")
      - {"features": {"c_min": ..., "c_max": ..., ...}}  # named keys inside the features object
      - {"c_min": ..., "c_max": ..., "c_avg": ..., "c_span": ..., "c_std": ..., "f_min": ..., "f_max": ...}

    Returns the vector as floats in TRAINING order: c_min, c_max, c_avg, c_span, c_std, f_min, f_max.
    Raises ValueError if no valid 7D vector can be found.
    """
    if not isinstance(sensor_payload, dict):
        raise ValueError("Capacitive payload must be a JSON object.")

    candidates = [sensor_payload]
    for key in ("data", "reading", "result"):
        sub = sensor_payload.get(key)
        if isinstance(sub, dict):
            candidates.append(sub)

    def named_vector(d):
        named = [d.get(k) for k in CAPACITIVE_FEATURES]
        if all(v is not None for v in named):
            try:
                vec = [float(v) for v in named]
            except (TypeError, ValueError):
                raise ValueError("Capacitive named features must be numeric: "
                                 f"{dict(zip(CAPACITIVE_FEATURES, named))}")
            if not all(np.isfinite(vec)):
                raise ValueError("Capacitive feature vector contains non-finite values.")
            return vec
        return None

    def as_vector(v):
        if isinstance(v, dict):
            vec = named_vector(v)
            if vec is not None:
                return vec
            raise ValueError(f"'features' object must contain the keys {CAPACITIVE_FEATURES}, "
                             f"got: {list(v.keys())}")
        if isinstance(v, (list, tuple)) and len(v) == 7:
            vec = [float(x) for x in v]
            if all(np.isfinite(vec)):
                return vec
            raise ValueError("Capacitive feature vector contains non-finite values.")
        raise ValueError(f"Expected a list of 7 numbers for the capacitive feature vector, got: {v!r}")

    last_error = None
    for cand in candidates:
        for key in ("features", "feature_vector", "features_7d"):
            if key in cand:
                try:
                    return as_vector(cand[key])
                except ValueError as exc:
                    last_error = exc
        vec = named_vector(cand)
        if vec is not None:
            return vec

    if last_error is not None:
        raise ValueError(str(last_error))
    raise ValueError(
        "Could not find a 7D capacitive feature vector in the payload. "
        f"Expected keys: {CAPACITIVE_FEATURES} or a 'features' list/object. "
        f"Got keys: {list(sensor_payload.keys())}"
    )


def _predict_capacitive(sensor_payload: Dict[str, Any]) -> Dict[str, Any]:
    """Runs the RandomForest on the extracted 7D vector. Raises ValueError/HTTPException on failure."""
    model = load_capacitive_model()
    if model is None:
        raise HTTPException(status_code=503, detail="Capacitive model (ore_rf_model.joblib) is not available on the server.")

    features = extract_capacitance_features(sensor_payload)

    start_time = time.perf_counter()
    X = np.array([features], dtype=np.float64)
    proba = model.predict_proba(X)[0]
    pred_idx = int(np.argmax(proba))
    # Match the lowercase convention used by the RGB ensemble (e.g. 'bornite')
    classes = [str(c).lower() for c in model.classes_]
    predicted_class = classes[pred_idx]
    confidence = float(proba[pred_idx])
    latency_ms = int((time.perf_counter() - start_time) * 1000)

    importances = {}
    if hasattr(model, "feature_importances_"):
        importances = {k: float(v) for k, v in zip(CAPACITIVE_FEATURES, model.feature_importances_)}

    feature_values = dict(zip(CAPACITIVE_FEATURES, features))

    fuzzy_res = fuzzy_engine.evaluate_capacitive(
        [{"label": c, "probability": float(p)} for c, p in zip(classes, proba)],
        sensor_data=feature_values
    )

    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "probabilities": [
            {"label": c, "probability": float(p)} for c, p in zip(classes, proba)
        ],
        "ensemble_breakdown": importances if importances else {"random_forest": confidence},
        "feature_values": feature_values,
        "feature_importances": importances,
        "latency_ms": latency_ms,
        "fuzzy_analysis": fuzzy_res,
    }

def patch_keras_file(filepath):
    if "fixed_" in filepath:
        return filepath
    dir_name = os.path.dirname(filepath)
    base_name = os.path.basename(filepath)
    fixed_path = os.path.join(dir_name, f"fixed_{base_name}")
    
    if os.path.exists(fixed_path):
        return fixed_path

    print(f"Patching {base_name}...")
    with zipfile.ZipFile(filepath, 'r') as zin:
        with zipfile.ZipFile(fixed_path, 'w') as zout:
            for item in zin.infolist():
                content = zin.read(item.filename)
                if item.filename == "config.json":
                    config = json.loads(content.decode('utf-8'))
                    def fix_config(obj):
                        if isinstance(obj, dict):
                            if obj.get('class_name') == 'InputLayer' and 'config' in obj:
                                if 'optional' in obj['config']:
                                    del obj['config']['optional']
                            if 'dtype' in obj:
                                obj['dtype'] = 'float32'
                            if 'dtype_policy' in obj:
                                if isinstance(obj['dtype_policy'], dict) and 'name' in obj['dtype_policy']:
                                    obj['dtype_policy']['name'] = 'float32'
                                else:
                                    obj['dtype_policy'] = 'float32'
                            for k, v in obj.items():
                                fix_config(v)
                        elif isinstance(obj, list):
                            for item in obj:
                                fix_config(item)
                    fix_config(config)
                    content = json.dumps(config).encode('utf-8')
                zout.writestr(item, content)
    return fixed_path

SHM_MODELS_DIR = "/dev/shm/orevision_models"

def get_optimized_model_path(filepath: str, is_microscopic: bool = False) -> str:
    """
    Returns the RAM-disk (/dev/shm) path if available, eliminating slow SSD disk reads.
    Falls back gracefully to the original file path if /dev/shm is unavailable.
    """
    if not is_microscopic:
        target_file = patch_keras_file(filepath)
    else:
        target_file = filepath

    if not os.path.exists("/dev/shm") or not os.path.isdir("/dev/shm"):
        return target_file
        
    try:
        os.makedirs(SHM_MODELS_DIR, exist_ok=True)
        fname = os.path.basename(target_file)
        shm_target = os.path.join(SHM_MODELS_DIR, fname)
        if os.path.exists(shm_target) and os.path.getsize(shm_target) == os.path.getsize(target_file):
            return shm_target
        import shutil
        shutil.copyfile(target_file, shm_target)
        return shm_target
    except Exception:
        return target_file

def warmup_ram_disk():
    """
    Pre-copies model weights (both RGB and Microscopic) into /dev/shm (Linux RAM-disk).
    This ensures that when predictions start, models load at DDR memory speeds (30+ GB/s).
    """
    if not os.path.exists("/dev/shm") or not os.path.isdir("/dev/shm"):
        return
    try:
        os.makedirs(SHM_MODELS_DIR, exist_ok=True)
        for root, _, files in os.walk(MODELS_DIR):
            for f in files:
                if f.endswith(".keras"):
                    src = os.path.join(root, f)
                    if "microscopic" not in root and "fixed_" not in f:
                        src = patch_keras_file(src)
                    dest = os.path.join(SHM_MODELS_DIR, os.path.basename(src))
                    if not os.path.exists(dest) or os.path.getsize(dest) != os.path.getsize(src):
                        import shutil
                        shutil.copyfile(src, dest)
                        print(f"Pre-warmed in RAM-disk: {os.path.basename(src)}")
    except Exception as exc:
        print(f"RAM-disk warmup warning: {exc}")

ENSEMBLE_MODELS = ['maxvit', 'coatnet', 'eva02', 'swintiny', 'convnextv2', 'convnextbase', 'mobilenet']

# Adjust these weights based on validation performance
MODEL_WEIGHTS = {
    'eva02': 0.35,
    'maxvit': 0.35,
    'swintiny': 0.06,
    'convnextv2': 0.06,
    'convnextbase': 0.06,
    'mobilenet': 0.06,
    'coatnet': 0.06,
}

# Used to accurately calculate frontend ETA based on model complexity (~56s total for full ensemble on GPU)
MODEL_TIME_WEIGHTS = {
    'maxvit': 12.0,
    'coatnet': 8.0,
    'eva02': 10.0,
    'swintiny': 6.0,
    'convnextv2': 7.0,
    'convnextbase': 8.0,
    'mobilenet': 5.0,
}

def available_rgb_models() -> List[str]:
    """Ensemble models whose .keras weights exist in the models directory."""
    if not os.path.exists(MODELS_DIR):
        return []
    return [m for m in ENSEMBLE_MODELS if os.path.exists(os.path.join(MODELS_DIR, f"{m}.keras"))]


def predict_rgb_model(model_name: str, img_batch: np.ndarray):
    """
    Loads a single ensemble model, predicts once, then unloads it so the
    ~2.3 GB of per-model weights are never resident all at once (6 GB VRAM /
    limited RAM — the full ensemble is ~8.5 GB).

    TF places the model on the GPU when one is visible to it, otherwise CPU.
    Returns (preds, load_seconds, predict_seconds). Raises on failure.
    """
    model_path = os.path.join(MODELS_DIR, f"{model_name}.keras")
    target_path = get_optimized_model_path(model_path, is_microscopic=False)

    t_load0 = time.perf_counter()
    model = tf_keras.models.load_model(target_path, custom_objects={"LayerScale": LayerScale})
    t_load1 = time.perf_counter()

    t_pred0 = time.perf_counter()
    preds = model.predict(img_batch, verbose=0)[0]
    t_pred1 = time.perf_counter()

    del model
    tf_keras.backend.clear_session()
    gc.collect()

    return preds, t_load1 - t_load0, t_pred1 - t_pred0


# ── Microscopic Modality Models ──────────────────────────────────────────────
MICROSCOPIC_MODELS_DIR = os.path.join(MODELS_DIR, "microscopic")

MICROSCOPIC_ENSEMBLE_MODELS = [
    'convnextsmall',
    'densenet201',
    'efficientnetv2medium',
    'swintiny',
    'xception'
]

MICROSCOPIC_MODEL_FILES = {
    'convnextsmall': 'ore_classifier_convnextsmall_final.keras',
    'densenet201': 'ore_classifier_densenet201_microscopic_final.keras',
    'efficientnetv2medium': 'ore_classifier_efficientnetv2medium_final.keras',
    'swintiny': 'ore_classifier_swintiny_final.keras',
    'xception': 'ore_classifier_xception_final.keras',
}

MICROSCOPIC_MODEL_WEIGHTS = {
    'convnextsmall': 0.25,
    'efficientnetv2medium': 0.25,
    'densenet201': 0.20,
    'swintiny': 0.15,
    'xception': 0.15,
}

MICROSCOPIC_TIME_WEIGHTS = {
    'convnextsmall': 11.0,
    'densenet201': 9.0,
    'efficientnetv2medium': 12.0,
    'swintiny': 8.0,
    'xception': 10.0,
}

def available_microscopic_models() -> List[str]:
    """Microscopic ensemble models whose .keras weights exist in the microscopic folder."""
    if not os.path.exists(MICROSCOPIC_MODELS_DIR):
        return []
    return [
        m for m in MICROSCOPIC_ENSEMBLE_MODELS
        if os.path.exists(os.path.join(MICROSCOPIC_MODELS_DIR, MICROSCOPIC_MODEL_FILES.get(m, f"{m}.keras")))
    ]

def predict_microscopic_model(model_name: str, img_batch: np.ndarray):
    """
    Loads a single microscopic model, predicts once, then unloads it so GPU VRAM is released.
    """
    filename = MICROSCOPIC_MODEL_FILES.get(model_name, f"{model_name}.keras")
    model_path = os.path.join(MICROSCOPIC_MODELS_DIR, filename)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Microscopic model not found: {model_path}")

    target_path = get_optimized_model_path(model_path, is_microscopic=True)

    t_load0 = time.perf_counter()
    if model_name == "swintiny":
        model = tf_keras.models.load_model(target_path)
    else:
        import keras
        model = keras.models.load_model(target_path)
    t_load1 = time.perf_counter()

    t_pred0 = time.perf_counter()
    preds = model.predict(img_batch, verbose=0)[0]
    t_pred1 = time.perf_counter()

    del model
    try:
        import keras
        keras.backend.clear_session()
    except Exception:
        pass
    tf_keras.backend.clear_session()
    gc.collect()

    return preds, t_load1 - t_load0, t_pred1 - t_pred0


# Load the capacitive model at server start (small, ~2 MB)
load_capacitive_model()

async def run_modality_inference(modality: str, sensor_payload: Dict[str, Any]) -> ModalityResult:
    """
    RGB ensemble inference: loads each ensemble model one at a time
    (GPU when visible to TF, otherwise CPU), predicts, then unloads it.
    """
    if modality == "capacitive":
        try:
            start_time = time.perf_counter()
            pred = await asyncio.to_thread(_predict_capacitive, sensor_payload)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))

        latency_ms = int((time.perf_counter() - start_time) * 1000)
        return ModalityResult(
            modality=modality,
            predicted_class=pred["predicted_class"],
            confidence=pred["confidence"],
            accuracy=CAPACITIVE_METRICS["accuracy"],
            precision=CAPACITIVE_METRICS["precision"],
            recall=CAPACITIVE_METRICS["recall"],
            f1=CAPACITIVE_METRICS["f1"],
            probabilities=[ClassProbability(**p) for p in pred["probabilities"]],
            ensemble_breakdown=pred["ensemble_breakdown"],
            latency_ms=latency_ms,
            sensor_data=sensor_payload,
            fuzzy_analysis=pred.get("fuzzy_analysis"),
        )

    if modality not in ("rgb", "microscopic") or "image_base64" not in sensor_payload:
        raise HTTPException(status_code=400, detail="Only RGB/microscopic image and capacitive sensor inference are supported via this API.")

    if modality == "microscopic":
        ensemble = available_microscopic_models()
        predict_fn = predict_microscopic_model
        weights_map = MICROSCOPIC_MODEL_WEIGHTS
        err_folder = "models_weights/microscopic"
    else:
        ensemble = available_rgb_models()
        predict_fn = predict_rgb_model
        weights_map = MODEL_WEIGHTS
        err_folder = "models_weights"

    if not ensemble:
        raise HTTPException(status_code=503, detail=f"No local models found in the {err_folder} folder!")

    start_time = time.perf_counter()

    try:
        # Decode and preprocess the image
        image_base64 = sensor_payload["image_base64"]
        img_bytes = base64.b64decode(image_base64)
        img_arr = np.frombuffer(img_bytes, dtype=np.uint8)
        img = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise ValueError("Failed to decode image.")

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_normalized = img.astype(np.float32) / 255.0
        img_normalized = (img_normalized - MEAN) / STD
        img_batch = np.expand_dims(img_normalized, axis=0)

        # Run Prediction (Ensemble — one model resident at a time)
        all_preds = []
        valid_model_names = []
        print(f"\n--- {modality.upper()} Ensemble Predictions ---")
        for model_name in ensemble:
            t0 = time.perf_counter()
            # Blocking load+predict off the event loop so other modalities can run concurrently
            try:
                preds, model_load_s, model_time = await asyncio.to_thread(predict_fn, model_name, img_batch)
            except Exception as exc:
                print(f"Failed to load/run {model_name}: {exc}")
                continue
            t1 = time.perf_counter()

            if np.any(np.isnan(preds)):
                print(f"Warning: {model_name} returned NaN predictions. Skipping.")
                continue
            all_preds.append(preds)
            valid_model_names.append(model_name)

            # Print individual model prediction
            single_pred_idx = int(np.argmax(preds))
            single_conf = float(preds[single_pred_idx])
            print(f"Model: {model_name:<20} | Prediction: {CLASSES[single_pred_idx]:<15} | Confidence: {single_conf:.4f} | Load: {model_load_s:.2f}s | Predict: {model_time:.2f}s")

        if not all_preds:
            raise ValueError("No valid predictions from the ensemble.")

        # Calculate weighted average
        weighted_preds = np.zeros_like(all_preds[0])
        total_weight = 0.0
        for i, model_name in enumerate(valid_model_names):
            weight = weights_map.get(model_name, 1.0)
            weighted_preds += all_preds[i] * weight
            total_weight += weight
            
        avg_preds = weighted_preds / total_weight
        pred_idx = int(np.argmax(avg_preds))
        confidence = float(avg_preds[pred_idx])
        predicted_class = CLASSES[pred_idx]
        
        ensemble_breakdown = {}
        for i, model_name in enumerate(valid_model_names):
            ensemble_breakdown[model_name] = float(all_preds[i][pred_idx])
        
        latency_ms = int((time.perf_counter() - start_time) * 1000)
        print("----------------------------")
        print(f"Ensemble Average          | Prediction: {predicted_class:<15} | Confidence: {confidence:.4f} | Total Time: {latency_ms / 1000:.2f}s\n")

        # Prepare class probabilities
        probabilities = [
            ClassProbability(label=c, probability=float(p)) 
            for c, p in zip(CLASSES, avg_preds)
        ]

    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Local Ensemble Inference failed: {str(exc)}")

    latency_ms = int((time.perf_counter() - start_time) * 1000)

    if modality == "microscopic":
        fuzzy_analysis = fuzzy_engine.evaluate_microscopic(probabilities)
    else:
        fuzzy_analysis = fuzzy_engine.evaluate_rgb(probabilities)

    return ModalityResult(
        modality=modality,
        predicted_class=CLASSES[pred_idx],
        confidence=confidence,
        accuracy=0.95,
        precision=0.94,
        recall=0.96,
        f1=0.95,
        probabilities=probabilities,
        ensemble_breakdown=ensemble_breakdown,
        latency_ms=latency_ms,
        raw_image_base64=image_base64,
        fuzzy_analysis=fuzzy_analysis,
    )
async def run_modality_inference_stream(modality: str, sensor_payload: Dict[str, Any]):
    """
    Yields JSON strings representing the progress of the inference.
    """
    import asyncio
    import json
    
    if modality == "capacitive":
        start_time = time.perf_counter()
        try:
            features = extract_capacitance_features(sensor_payload)
        except ValueError as exc:
            yield json.dumps({"error": str(exc)})
            return

        yield json.dumps({"status": "features_ready", "features": features, "reading": sensor_payload})
        await asyncio.sleep(0.3)
        yield json.dumps({"status": "inferring", "model": "random_forest", "progress": 50,
                          "eta_seconds": 1.0, "eta_floor": 0.0})
        try:
            pred = await asyncio.to_thread(_predict_capacitive, sensor_payload)
        except HTTPException as exc:
            yield json.dumps({"error": exc.detail})
            return
        except Exception as exc:
            yield json.dumps({"error": f"Capacitive inference failed: {str(exc)}"})
            return

        latency_ms = int((time.perf_counter() - start_time) * 1000)
        result = {
            "status": "done",
            "result": {
                "modality": modality,
                "predicted_class": pred["predicted_class"],
                "confidence": pred["confidence"],
                "accuracy": CAPACITIVE_METRICS["accuracy"],
                "precision": CAPACITIVE_METRICS["precision"],
                "recall": CAPACITIVE_METRICS["recall"],
                "f1": CAPACITIVE_METRICS["f1"],
                "probabilities": pred["probabilities"],
                "ensemble_breakdown": pred["ensemble_breakdown"],
                "latency_ms": latency_ms,
                "sensor_data": sensor_payload,
                "fuzzy_analysis": pred.get("fuzzy_analysis"),
            }
        }
        yield json.dumps({"status": "inferring", "model": "Finishing up...", "progress": 100})
        await asyncio.sleep(0.3)
        yield json.dumps(result)
        return

    if modality not in ("rgb", "microscopic") or "image_base64" not in sensor_payload:
        yield json.dumps({"error": "Only RGB/microscopic image and capacitive sensor inference are supported via this API."})
        return

    if modality == "microscopic":
        ensemble = available_microscopic_models()
        predict_fn = predict_microscopic_model
        weights_map = MICROSCOPIC_MODEL_WEIGHTS
        time_weights_map = MICROSCOPIC_TIME_WEIGHTS
        err_folder = "models_weights/microscopic"
    else:
        ensemble = available_rgb_models()
        predict_fn = predict_rgb_model
        weights_map = MODEL_WEIGHTS
        time_weights_map = MODEL_TIME_WEIGHTS
        err_folder = "models_weights"

    if not ensemble:
        yield json.dumps({"error": f"No local models found in the {err_folder} folder!"})
        return

    start_time = time.perf_counter()

    try:
        # Decode and preprocess the image
        image_base64 = sensor_payload["image_base64"]
        yield json.dumps({"status": "image_ready", "image_base64": image_base64})
        
        # small sleep to allow frontend to render the image
        await asyncio.sleep(0.5)

        img_bytes = base64.b64decode(image_base64)
        img_arr = np.frombuffer(img_bytes, dtype=np.uint8)
        img = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
        
        if img is None:
            yield json.dumps({"error": "Failed to decode image."})
            return

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_normalized = img.astype(np.float32) / 255.0
        img_normalized = (img_normalized - MEAN) / STD
        img_batch = np.expand_dims(img_normalized, axis=0)
            
        all_preds = []
        valid_model_names = []
        
        total_expected_time = sum(time_weights_map.get(m, 10.0) for m in ensemble)
        elapsed_expected_time = 0.0
        
        print(f"\n--- {modality.upper()} Ensemble Stream Predictions ---")
        for i, model_name in enumerate(ensemble):
            remaining_expected_time = total_expected_time - elapsed_expected_time
            eta_floor = remaining_expected_time - time_weights_map.get(model_name, 10.0)
            progress = int((elapsed_expected_time / max(total_expected_time, 1.0)) * 100)
            yield json.dumps({
                "status": "inferring", 
                "model": model_name, 
                "progress": progress,
                "eta_seconds": remaining_expected_time,
                "eta_floor": eta_floor
            })
            
            # Run load+predict in a thread to avoid blocking the event loop completely
            t0 = time.perf_counter()
            try:
                preds, model_load_s, model_time = await asyncio.to_thread(predict_fn, model_name, img_batch)
            except Exception as exc:
                print(f"Failed to load/run {model_name}: {exc}")
                elapsed_expected_time += time_weights_map.get(model_name, 10.0)
                continue
            t1 = time.perf_counter()
            
            elapsed_expected_time += time_weights_map.get(model_name, 10.0)
            
            if np.any(np.isnan(preds)):
                print(f"Warning: {model_name} returned NaN predictions. Skipping.")
                continue
                
            all_preds.append(preds)
            valid_model_names.append(model_name)
            
            single_pred_idx = int(np.argmax(preds))
            single_conf = float(preds[single_pred_idx])
            print(f"Model: {model_name:<20} | Prediction: {CLASSES[single_pred_idx]:<15} | Confidence: {single_conf:.4f} | Load: {model_load_s:.2f}s | Predict: {model_time:.2f}s | Total: {model_load_s + model_time:.2f}s")

        if not all_preds:
            yield json.dumps({"error": "No valid predictions from the ensemble."})
            return

        # Calculate weighted average
        weighted_preds = np.zeros_like(all_preds[0])
        total_weight = 0.0
        for i, model_name in enumerate(valid_model_names):
            weight = weights_map.get(model_name, 1.0)
            weighted_preds += all_preds[i] * weight
            total_weight += weight
            
        avg_preds = weighted_preds / total_weight
        pred_idx = int(np.argmax(avg_preds))
        confidence = float(avg_preds[pred_idx])
        predicted_class = CLASSES[pred_idx]
        
        ensemble_breakdown = {}
        for i, model_name in enumerate(valid_model_names):
            ensemble_breakdown[model_name] = float(all_preds[i][pred_idx])

        latency_ms = int((time.perf_counter() - start_time) * 1000)
        print("----------------------------")
        print(f"Ensemble Average          | Prediction: {predicted_class:<15} | Confidence: {confidence:.4f} | Total Time: {latency_ms / 1000:.2f}s\n")

        probabilities = [
            {"label": c, "probability": float(p)}
            for c, p in zip(CLASSES, avg_preds)
        ]

    except Exception as exc:
        yield json.dumps({"error": f"Local Ensemble Inference failed: {str(exc)}"})
        return

    latency_ms = int((time.perf_counter() - start_time) * 1000)

    if modality == "microscopic":
        fuzzy_analysis = fuzzy_engine.evaluate_microscopic(probabilities)
    else:
        fuzzy_analysis = fuzzy_engine.evaluate_rgb(probabilities)

    result = {
        "status": "done",
        "result": {
            "modality": modality,
            "predicted_class": predicted_class,
            "confidence": confidence,
            "accuracy": 0.95,
            "precision": 0.94,
            "recall": 0.96,
            "f1": 0.95,
            "probabilities": probabilities,
            "ensemble_breakdown": ensemble_breakdown,
            "latency_ms": latency_ms,
            "raw_image_base64": image_base64,
            "fuzzy_analysis": fuzzy_analysis,
        }
    }
    yield json.dumps({"status": "inferring", "model": "Finishing up...", "progress": 100})
    await asyncio.sleep(0.5)
    yield json.dumps(result)
