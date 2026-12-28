"""Run the same SCIN photos through the hosted Qwen-Image-Layered demo (no weights are downloaded).

Needs HF_TOKEN (a free account's ZeroGPU quota). Finished images are skipped, so re-run after the quota resets.
"""

import io
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from gradio_client import Client, handle_file
from PIL import Image

from decompose import CASES, SCIN, composite, error, on_checkerboard, sheet

# The official Qwen/Qwen-Image-Layered demo asks ZeroGPU for more time than a free account may request (360 s), so this
# uses a public community demo of the same model. It quantizes the transformer to int8 and asks for 163 s per image.
SPACE = "gabrielkwan/qwen-image-layered-demo"
# Quota may not cover all eight, so go in order of how informative the comparison is.
ORDER = [4, 7, 3, 6, 1, 2, 5, 0]
SETTINGS = dict(seed=0, randomize_seed=False, prompt="", neg_prompt=" ", true_guidance_scale=4.0,
                num_inference_steps=50, layers=4, cfg_norm=True, use_en_prompt=True)  # the model's recommended defaults, fixed seed


def main(out):
    client = None
    rows, metrics, failure = [], [], None
    for image_id, tone, condition, (fx, fy) in (CASES[i] for i in ORDER):
        source = out / f"{image_id}_original.png"
        paths = [out / f"{image_id}_qwen_{i}.png" for i in range(SETTINGS["layers"])]
        if not all(p.exists() for p in paths):
            if failure:
                continue
            data = urllib.request.urlopen(f"{SCIN}{image_id}.png", timeout=60).read()
            Image.open(io.BytesIO(data)).convert("RGB").save(source)
            try:
                client = client or Client(SPACE, token=os.environ["HF_TOKEN"])
                gallery = client.predict(input_image=handle_file(source), api_name="/decompose", **SETTINGS)[0]
            except Exception as e:  # quota and Space errors: report verbatim and stop calling
                failure = f"{type(e).__name__}: {e}"
                print("STOPPED:", failure, flush=True)
                continue
            assert len(gallery) == len(paths), f"expected {len(paths)} layers, got {len(gallery)}"
            for item, path in zip(gallery, paths):
                Image.open(item["image"]).convert("RGBA").save(path)

        layers = [Image.open(p).convert("RGBA") for p in paths]
        original = Image.open(source).convert("RGB").resize(layers[0].size, Image.LANCZOS)
        recomposite = composite(layers)
        mae, psnr = error(original, recomposite)
        alphas = [np.asarray(layer)[..., 3] > 127 for layer in layers]
        x, y = int(fx * original.width), int(fy * original.height)
        row = {
            "image_id": image_id,
            "monk_tone": tone,
            "condition": condition,
            "size": "x".join(map(str, layers[0].size)),
            # per layer, bottom first
            "layer_coverage_pct": " ".join(f"{100 * a.mean():.1f}" for a in alphas),
            "click_in_layer": " ".join(str(int(a[y, x])) for a in alphas),
            "mae_0_255": round(float(mae), 3),
            "psnr_db": round(float(psnr), 2),
        }
        metrics.append(row)
        print(row, flush=True)
        images = {"original": original, "recomposite": recomposite}
        images |= {f"layer {i}": on_checkerboard(layer) for i, layer in enumerate(layers, 1)}
        rows.append((f"{image_id} | Monk {tone} | {condition}", images))

    if rows:
        columns = ["original", *(f"layer {i}" for i in range(1, SETTINGS["layers"] + 1)), "recomposite"]
        sheet(rows, columns, out / "contact_qwen.jpg")
        pd.DataFrame(metrics).to_csv(out / "metrics_qwen.csv", index=False)
    print(f"done {len(rows)}/{len(CASES)}")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "results"))
