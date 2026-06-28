import json
import os
from digital_cosmos_api import generate_media

prompt_text = """
{
    "3": {
        "class_type": "KSampler",
        "inputs": {
            "cfg": 8,
            "denoise": 1,
            "latent_image": [
                "5",
                0
            ],
            "model": [
                "4",
                0
            ],
            "negative": [
                "7",
                0
            ],
            "positive": [
                "6",
                0
            ],
            "sampler_name": "euler",
            "scheduler": "normal",
            "seed": 8566257,
            "steps": 20
        }
    },
    "4": {
        "class_type": "CheckpointLoaderSimple",
        "inputs": {
            "ckpt_name": "v1-5-pruned-emaonly.safetensors"
        }
    },
    "5": {
        "class_type": "EmptyLatentImage",
        "inputs": {
            "batch_size": 1,
            "height": 512,
            "width": 512
        }
    },
    "6": {
        "class_type": "CLIPTextEncode",
        "inputs": {
            "clip": [
                "4",
                1
            ],
            "text": "masterpiece best quality girl"
        }
    },
    "7": {
        "class_type": "CLIPTextEncode",
        "inputs": {
            "clip": [
                "4",
                1
            ],
            "text": "bad hands"
        }
    },
    "8": {
        "class_type": "VAEDecode",
        "inputs": {
            "samples": [
                "3",
                0
            ],
            "vae": [
                "4",
                2
            ]
        }
    },
    "9": {
        "class_type": "SaveImage",
        "inputs": {
            "filename_prefix": "ComfyUI",
            "images": [
                "8",
                0
            ]
        }
    }
}
"""

if __name__ == "__main__":
    prompt_dict = json.loads(prompt_text)

    # Customize the prompt
    prompt_dict["6"]["inputs"]["text"] = "Digital Cosmos, cinematic 3D render, masterpiece"
    prompt_dict["3"]["inputs"]["seed"] = 42

    print("Sending workflow to ComfyUI/DREVyUI backend...")

    try:
        images_output = generate_media(prompt_dict)

        # Save output images
        output_dir = "digital_cosmos_output"
        os.makedirs(output_dir, exist_ok=True)

        for node_id, images in images_output.items():
            for idx, image_data in enumerate(images):
                filename = os.path.join(output_dir, f"output_{node_id}_{idx}.png")
                with open(filename, "wb") as f:
                    f.write(image_data)
                print(f"Saved generated media to {filename}")

        print("Pipeline execution complete.")

    except Exception as e:
        print(f"Failed to generate media: {e}")
        print("Ensure ComfyUI backend is running at 127.0.0.1:8188")
