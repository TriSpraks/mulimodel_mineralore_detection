import os
from huggingface_hub import hf_hub_download

from export_onnx import export_model
from inference import ENSEMBLE_MODELS, MODELS_DIR

MODELS_INFO = {
    "mobilenet": {"repo": "Keerthana2105/mineral-rgb-mobilenet", "file": "mobilenet.keras"},
    "densenet201": {"repo": "Keerthana2105/mineral-rgb-densenet201", "file": "densenet201.keras"},
    "resnet50v2": {"repo": "Keerthana2105/mineral-rgb-resnet50v2", "file": "resnet50v2.keras"},
    "resnet101v2": {"repo": "Keerthana2105/mineral-rgb-resnet101v2", "file": "resnet101v2.keras"},
    "efficientnetv2m": {"repo": "Keerthana2105/mineral-rgb-efficientnetv2m", "file": "efficientnetv2m.keras"},
    "inceptionresnetv2": {"repo": "Keerthana2105/mineral-rgb-inceptionresnetv2", "file": "inceptionresnetv2.keras"},
    "xception": {"repo": "Keerthana2105/mineral-rgb-xception", "file": "xception.keras"},
    "swintiny": {"repo": "Keerthana2105/mineral-rgb-swintiny", "file": "swintiny.keras"},
    "maxvit": {"repo": "Keerthana2105/mineral-rgb-maxvit", "file": "maxvit.keras"},
    "coatnet": {"repo": "Keerthana2105/mineral-rgb-coatnet", "file": "coatnet.keras"},
    "eva02": {"repo": "Keerthana2105/mineral-rgb-eva02", "file": "eva02.keras"},
    "convnextbase": {"repo": "Keerthana2105/mineral-rgb-convnextbase", "file": "convnextbase.keras"},
    "convnextv2": {"repo": "Keerthana2105/mineral-rgb-convnextv2", "file": "convnextv2.keras"}
}


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    print("Starting download of all 13 models into models_weights/ (with auto ONNX export for ensemble models)...")
    for name, info in MODELS_INFO.items():
        target_path = os.path.join(MODELS_DIR, info["file"])
        if os.path.exists(target_path):
            print(f"Skipping download for {name} - already exists at {target_path}")
        else:
            print(f"Downloading {name}...")
            try:
                target_path = hf_hub_download(
                    repo_id=info["repo"],
                    filename=info["file"],
                    local_dir=MODELS_DIR,
                    local_dir_use_symlinks=False,
                )
                print(f"Successfully downloaded {name} to {target_path}")
            except Exception as e:
                print(f"Failed to download {name}: {e}")
                continue

        if name in ENSEMBLE_MODELS:
            try:
                export_model(name, keras_path=target_path)
            except Exception as e:
                print(f"Warning: auto ONNX export failed for {name} (will use .keras): {e}")


if __name__ == "__main__":
    main()
