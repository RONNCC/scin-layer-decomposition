# Layer decomposition of SCIN skin photos: first results

A small experiment: can image layer decomposition split a skin photo into "lesion" and "skin" layers?
Eight photos from [SCIN](https://github.com/google-research-datasets/scin), one GPU job, no tuning.
This is not a medical tool, and no clinician has reviewed the outputs.

## Verdict

- **LayerD: no.** It did not separate lesion from skin in any of the 8 images. It returned no foreground layer for 6.
  On one it peeled off the whole arm, rash included. On another it peeled off only the black privacy boxes.
  That fits a model trained on graphic designs.
- **SAM 2 + LaMa baseline: partly, and only with help.** It needs a hand-placed click on the lesion.
  By eye, 2 of 8 are clean (molluscum, actinic keratosis). The other 6 catch part of the lesion or spill onto skin:
  one of two eczema patches, one psoriasis plaque of many, the abscess centre without its red rim.
  This is segmentation plus inpainting, not learned layer decomposition.
- **The baseline depends on which SAM 2 mask is taken.** The script takes the smallest of three candidates, which often has
  very low model confidence (0.03 to 0.18 on 4 images). On those 4, the highest-confidence mask covers 52 to 69% of the photo.
- There are no ground-truth lesion masks here, so there is no segmentation score.

## Results

LayerD (automatic):

![LayerD contact sheet](results/contact_layerd.jpg)

SAM 2 + LaMa (one click, cyan circle):

![SAM 2 + LaMa contact sheet](results/contact_sam2_lama.jpg)

### Recomposite error

Layers alpha-composited bottom to top, compared with the original. MAE is on a 0 to 255 scale.
Full table: [results/metrics.csv](results/metrics.csv).

| Image ID | Monk tone | Label | LayerD layers | LayerD MAE / PSNR | SAM 2 + LaMa MAE / PSNR |
|---|---|---|---|---|---|
| -4269285436456284452 | 1 | Allergic contact dermatitis | 0 | 0 / inf | 0.476 / 42.3 |
| 267232830417622013 | 2 | Eczema | 0 | 0 / inf | 0.012 / 59.0 |
| -6385477427467728982 | 3 | Psoriasis | 0 | 0 / inf | 0.045 / 48.9 |
| -2501276899066320508 | 4 | Contact dermatitis | 1 | 0.081 / 46.7 | 0.056 / 50.9 |
| 5148079795250065628 | 4 | Molluscum contagiosum | 0 | 0 / inf | 0.006 / 60.6 |
| 1109308801959738278 | 5 | Vasculitis of the skin | 0 | 0 / inf | 0.041 / 53.8 |
| -3536892141642532312 | 6 | Actinic keratosis | 0 | 0 / inf | 0.028 / 52.3 |
| 8678539998879670935 | 7 | Abscess | 1 | 0.083 / 39.6 | 0.014 / 57.3 |

**Low error does not mean a good split.** Zero layers gives a perfect score because the "background" is the input.
The baseline's foreground is original pixels, so its only error is the inpainted ring just outside the mask.

## Method

- **[LayerD](https://github.com/CyberAgentAILab/LayerD)** (ICCV 2025), commit `21aef93`, weights
  [`cyberagent/layerd-birefnet`](https://huggingface.co/cyberagent/layerd-birefnet) with LaMa inpainting, default settings,
  up to 3 iterations. Its optional OCR feature is not installed or used.
- **Baseline:** [SAM 2.1 large](https://huggingface.co/facebook/sam2.1-hiera-large) with one positive click,
  smallest non-empty mask, dilated 8 px, filled with the same LaMa model.
- Both model repos are public and ungated, under Apache-2.0.
- LayerDecomp (Adobe, CVPR 2025) was not run: its [repository](https://github.com/Rayjryang/LayerDecomp) held only the
  project page, with no code or weights, when checked in December 2026.

**Image choice:** close-up shots, dermatologist confidence 4 or higher, no head, groin or buttock photos,
then picked by hand to avoid faces and tattoos and to vary skin tone and condition.
Monk tones 1 to 7 are covered; nothing darker than 7. "Label" is the first dermatologist label, not a confirmed diagnosis.

## Run it

Needs a Slurm cluster with a CUDA GPU, a `python/3.12.5` module (edit `run.sbatch` if yours differs) and internet on compute nodes.

```bash
sbatch -A <account> -q <qos> -p <partition> run.sbatch
```

It installs into a temporary directory, downloads the 8 images and the weights, and writes all layers, both contact
sheets and `metrics.csv` to `results/`. The recorded run took about 3 minutes on one Quadro RTX 6000
(torch 2.14.1+cu126, transformers 4.57.6).

## Data licence and attribution

The photos and labels shown here come from the **SCIN (Skin Condition Image Network) dataset**,
<https://github.com/google-research-datasets/scin>, released by Google Research under the
[SCIN Data Use License](https://github.com/google-research-datasets/scin/blob/main/LICENSE).
The material is offered as-is, without warranties (Section 5 of that licence).

**Modified:** the images in `results/` are resized, decomposed into layers, masked, inpainted, recomposited,
annotated and arranged into contact sheets. These adapted images are under the same SCIN Data Use License.
The black boxes on one photo are in the source image.

The licence forbids any attempt to re-identify the people who contributed. This project is not affiliated with
or endorsed by Google.

Ward A, et al. *Creating an Empirical Dermatology Dataset Through Crowdsourcing With Web Search Advertisements.*
JAMA Network Open. 2024;7(11):e2446615. <https://doi.org/10.1001/jamanetworkopen.2024.46615>
