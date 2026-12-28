"""Layer-decompose a few SCIN photos with LayerD and with a SAM 2 + LaMa baseline."""

import io
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

SCIN = "https://storage.googleapis.com/dx-scin-public-data/dataset/images/"
LAYERD = ("cyberagent/layerd-birefnet", "679f743cd001fb5d6360e59e8e1904678c5fa734")
SAM2 = ("facebook/sam2.1-hiera-large", "665f8e2ad61cf5f53d65644ff27c8ee525124610")
# image id, Monk skin tone (US label), first dermatologist label, hand-placed lesion click (x, y as fractions)
CASES = [
    ("-4269285436456284452", 1, "Allergic contact dermatitis", (0.46, 0.625)),
    ("267232830417622013", 2, "Eczema", (0.40, 0.43)),
    ("-6385477427467728982", 3, "Psoriasis", (0.28, 0.485)),
    ("-2501276899066320508", 4, "Contact dermatitis", (0.46, 0.36)),
    ("5148079795250065628", 4, "Molluscum contagiosum", (0.50, 0.495)),
    ("1109308801959738278", 5, "Vasculitis of the skin", (0.385, 0.556)),
    ("-3536892141642532312", 6, "Actinic keratosis", (0.515, 0.48)),
    ("8678539998879670935", 7, "Abscess", (0.527, 0.56)),
]


def composite(layers):
    """Alpha-composite RGBA layers, bottom first."""
    out = layers[0].convert("RGBA")
    for layer in layers[1:]:
        out = Image.alpha_composite(out, layer)
    return out.convert("RGB")


def error(original, recomposite):
    """Mean absolute error (0-255) and PSNR (dB) over RGB pixels."""
    diff = np.asarray(original, np.float64) - np.asarray(recomposite, np.float64)
    mse = np.mean(diff**2)
    return np.abs(diff).mean(), 10 * np.log10(255**2 / mse) if mse else float("inf")


def on_checkerboard(layer):
    yy, xx = np.indices((layer.height, layer.width))
    board = np.where(((xx // 24 + yy // 24) % 2)[..., None], 255, 190).astype(np.uint8).repeat(3, axis=2)
    return composite([Image.fromarray(board), layer])


def sheet(rows, columns, path):
    """rows: (label, {column: image}). Missing columns are drawn as 'none'."""
    w, h, pad = 270, 360, 8
    font = ImageFont.load_default(size=15)
    out = Image.new("RGB", (len(columns) * (w + pad), 26 + len(rows) * (h + 24 + pad)), "white")
    draw = ImageDraw.Draw(out)
    for c, name in enumerate(columns):
        draw.text((c * (w + pad) + 4, 4), name, fill="black", font=font)
    for r, (label, images) in enumerate(rows):
        y = 26 + r * (h + 24 + pad)
        draw.text((4, y + 3), label, fill="black", font=font)
        for c, name in enumerate(columns):
            x = c * (w + pad)
            if name in images:
                thumb = images[name].copy()
                thumb.thumbnail((w, h))
                out.paste(thumb, (x, y + 22))
            else:
                draw.text((x + w // 2 - 16, y + h // 2), "none", fill="gray", font=font)
    out.save(path, quality=88)


def main(out):
    # Imported here so qwen_space.py can reuse the helpers above without the GPU stack.
    import torch
    from huggingface_hub import snapshot_download
    from layerd import LayerD
    from scipy.ndimage import binary_dilation
    from transformers import Sam2Model, Sam2Processor

    red = Image.new("RGB", (8, 8), "red")
    assert error(red, composite([red]))[0] == 0 and error(red, Image.new("RGB", (8, 8)))[0] == 85

    assert torch.cuda.is_available()
    print("GPU:", torch.cuda.get_device_name(), "| torch", torch.__version__)
    out.mkdir(parents=True, exist_ok=True)
    layerd = LayerD(matting_hf_card=snapshot_download(LAYERD[0], revision=LAYERD[1]), device="cuda")
    processor = Sam2Processor.from_pretrained(SAM2[0], revision=SAM2[1])
    sam = Sam2Model.from_pretrained(SAM2[0], revision=SAM2[1]).to("cuda").eval()

    metrics, layerd_rows, sam_rows = [], [], []
    for image_id, tone, condition, (fx, fy) in CASES:
        data = urllib.request.urlopen(f"{SCIN}{image_id}.png", timeout=60).read()
        image = Image.open(io.BytesIO(data)).convert("RGB")
        rgb = np.array(image)
        x, y = round(fx * image.width), round(fy * image.height)
        label = f"{image_id} | Monk {tone} | {condition}"

        def record(method, layers, stem):
            for i, layer in enumerate(layers):
                layer.save(out / f"{image_id}_{stem}_{i}.png")
            recomposite = composite(layers)
            mae, psnr = error(image, recomposite)
            alphas = [np.asarray(layer)[..., 3] > 127 for layer in layers[1:]]
            row = {
                "image_id": image_id,
                "monk_tone": tone,
                "condition": condition,
                "method": method,
                "foreground_layers": len(alphas),
                "foreground_coverage_pct": round(100 * np.logical_or.reduce(alphas).mean(), 2) if alphas else 0.0,
                "click_in_foreground": any(bool(a[y, x]) for a in alphas),
                "mae_0_255": round(float(mae), 3),
                "psnr_db": round(float(psnr), 2),
            }
            metrics.append(row)
            print(row, flush=True)
            return recomposite

        # LayerD: fully automatic, returns [background, foreground (bottom), ..., foreground (top)]
        layers = layerd.decompose(image)
        recomposite = record("layerd", layers, "layerd")
        images = {"original": image, "background": layers[0].convert("RGB"), "recomposite": recomposite}
        images |= {f"layer {i}": on_checkerboard(layer) for i, layer in enumerate(layers[1:], 1)}
        layerd_rows.append((label, images))

        # Baseline: one click -> smallest of SAM 2's three candidate masks -> LaMa fills the hole
        inputs = processor(images=image, input_points=[[[[x, y]]]], input_labels=[[[1]]], return_tensors="pt").to("cuda")
        with torch.inference_mode():
            result = sam(**inputs)
        masks = processor.post_process_masks(result.pred_masks.cpu(), inputs["original_sizes"].cpu())[0][0].numpy() > 0
        areas = masks.mean(axis=(1, 2))
        print(label, "SAM mask areas", areas.round(4), "scores", result.iou_scores[0, 0].cpu().numpy().round(3))
        mask = masks[min((a, i) for i, a in enumerate(areas) if a > 0)[1]]
        hole = binary_dilation(mask, iterations=8)
        background = np.where(hole[..., None], layerd.inpaint_model(rgb, hole), rgb)
        layers = [
            Image.fromarray(background).convert("RGBA"),
            Image.fromarray(np.dstack([rgb, mask.astype(np.uint8) * 255]), "RGBA"),
        ]
        recomposite = record("sam2+lama", layers, "sam")
        marked = image.copy()
        r = image.width // 60
        ImageDraw.Draw(marked).ellipse((x - r, y - r, x + r, y + r), outline="cyan", width=max(3, r // 3))
        sam_rows.append((label, {
            "original + click": marked,
            "lesion layer": on_checkerboard(layers[1]),
            "background": layers[0].convert("RGB"),
            "recomposite": recomposite,
        }))

    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
    sheet(layerd_rows, ["original", "background", "layer 1", "layer 2", "layer 3", "recomposite"], out / "contact_layerd.jpg")
    sheet(sam_rows, ["original + click", "lesion layer", "background", "recomposite"], out / "contact_sam2_lama.jpg")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "results"))
