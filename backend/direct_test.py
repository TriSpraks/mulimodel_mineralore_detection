import asyncio
import json
from inference import run_modality_inference

async def main():
    print("Reading image...")
    with open("test_image_base64.txt", "r") as f:
        b64 = f.read().strip()
    
    print("Running direct local inference (bypassing DB)...")
    payload = {"image_base64": b64, "resolution": [384, 384]}
    
    # Run inference directly
    result = await run_modality_inference("rgb", payload)
    
    print("\n========= ENSEMBLE RESULT =========")
    print("Predicted Class:", result.predicted_class)
    print("Confidence:", result.confidence)
    
    print("\nProbabilities:")
    for prob in result.probabilities:
        print(f"  - {prob.label}: {prob.probability:.4f}")

if __name__ == "__main__":
    asyncio.run(main())
