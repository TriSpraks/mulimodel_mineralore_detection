import os
from huggingface_hub import hf_hub_download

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
    print("Starting download of all 13 models. This may take a while (13.1 GB)...")
    for name, info in MODELS_INFO.items():
        if os.path.exists(info["file"]):
            print(f"Skipping {name} - already downloaded!")
            continue
            
        print(f"Downloading {name}...")
        try:
            downloaded_path = hf_hub_download(
                repo_id=info["repo"], 
                filename=info["file"], 
                local_dir=".",  # Download straight to current directory
                local_dir_use_symlinks=False
            )
            print(f"Successfully downloaded {name} to {downloaded_path}")
        except Exception as e:
            print(f"Failed to download {name}: {e}")

if __name__ == "__main__":
    main()
