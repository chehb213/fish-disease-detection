# Fish Disease Detection via Computer Vision

A small, self-contained project applying deep-learning image classification
to fish disease detection — a step from wet-lab aquaculture pathology
research toward automated, vision-based health monitoring in smart
aquaculture systems.

## Motivation

My background is in aquatic animal disease research and immunology —
studying how freshwater fish respond to bacterial challenge (e.g. motile
*Aeromonas* infections) and how dietary interventions (immunostimulant
supplements, as a sustainable alternative to antibiotics) affect blood
biochemistry, antioxidant enzyme activity, immune gene expression, and
survival after infection.

That work relied on lab assays (blood biochemistry panels, qPCR, mortality
tracking under controlled challenge trials) to detect and quantify disease
state. This project asks a complementary question: how much of that disease
state is visible directly from an external photograph of the fish, and can
a model learn to flag it automatically? Diseases like motile *Aeromonas*
septicemia, fungal infections (*Saprolegnia*), and parasitic infestations
(e.g. *Ichthyophthirius multifiliis* / "Ich") each tend to leave distinct
external signs — hemorrhagic streaks, cottony fungal patches, discrete white
spots — which is exactly the kind of pattern convolutional networks are
good at picking up.

## The problem

Automated visual disease screening in aquaculture faces a few recurring
challenges, distinct from generic image classification:

- **Small, imbalanced datasets.** Healthy fish are cheap to photograph in
  bulk; a specific disease outbreak captured on camera is comparatively
  rare. A model trained naively will just learn to always predict "healthy."
- **Visual similarity between distinct diseases.** Early-stage lesions from
  different pathogens can look superficially alike, and underwater/tank
  lighting adds further variability.
- **The cost of a false negative vs. a false positive is asymmetric.**
  Missing a real infection (false negative) risks an unchecked outbreak;
  a false alarm on a healthy fish just costs an unnecessary inspection.
  Accuracy alone hides this asymmetry — per-class recall does not.

## Two approaches implemented

Mirroring the "start simple, then use the standard tool" structure common
in this kind of applied-ML project:

1. **Baseline: a small CNN trained from scratch** (`--model simple_cnn`) —
   establishes what raw pixels and a shallow network can learn unaided, and
   gives a concrete reference point for how much transfer learning helps.

2. **Transfer learning: MobileNetV2 pretrained on ImageNet** (`--model
   transfer`, the default) — the classification head is replaced and
   fine-tuned on the fish-disease classes. This is the standard approach in
   the aquaculture computer-vision literature, since labeled fish-disease
   datasets are typically far too small (hundreds, not millions, of images)
   to train a deep CNN from scratch effectively.

Both models are trained with **inverse-frequency class-weighted loss** to
counteract the healthy/disease imbalance described above, rather than
relying on naive accuracy to look good by ignoring rare classes.

## Interpretability: Grad-CAM

A high validation accuracy number is not sufficient evidence that a model
has learned the right thing — it could just as easily be keying off tank
background color or lighting artifacts correlated by chance with a given
class in a small dataset. `src/gradcam.py` implements Grad-CAM
(Selvaraju et al., 2017) to visualize *which pixels* drove a given
prediction, overlaid as a heatmap on the original image. This is the
qualitative equivalent of the variance-check step you'd want in any
statistical model: verify the mechanism, not just the headline metric.

## Evaluation beyond accuracy

`src/evaluate.py` reports a full per-class precision/recall/F1 breakdown
and a confusion matrix, rather than a single accuracy number, specifically
because recall on the disease classes (not the healthy class) is the
metric that matters clinically.

## Project structure

```
fish-disease-detection/
├── src/
│   ├── data.py        # ImageFolder loading + synthetic demo-data generator
│   ├── model.py        # SimpleCNN and MobileNetV2 transfer-learning model
│   ├── train.py         # Training loop, class-weighted loss
│   ├── evaluate.py      # Confusion matrix, per-class precision/recall/F1
│   └── gradcam.py       # Grad-CAM interpretability
├── generate_demo_images.py   # Save a few sample synthetic images to look at
├── requirements.txt
└── README.md
```

## Usage

```bash
pip install -r requirements.txt
```

### 1. Demo mode (no real data required)

Runs the full pipeline end-to-end on procedurally generated synthetic
images (a simple fish silhouette with painted-on lesion patterns standing
in for real disease symptoms). This validates that the code runs correctly
before any real dataset is available — **accuracy on synthetic data is not
biologically meaningful**, it only confirms the pipeline works.

```bash
python generate_demo_images.py          # optional: look at demo_samples/*.png first
python src/train.py --demo --epochs 8
python src/evaluate.py --demo --checkpoint outputs/best_model.pt
python src/gradcam.py --checkpoint outputs/best_model.pt --image demo_samples/aeromonas_hydrophila_0.png
```

### 2. Real data mode

Organize images in the standard `ImageFolder` layout, one subfolder per
class:

```
data/
  healthy/*.jpg
  aeromonas_hydrophila/*.jpg
  saprolegnia/*.jpg
  ich_white_spot/*.jpg
```

```bash
python src/train.py --data-dir data/ --model transfer --epochs 20
python src/evaluate.py --data-dir data/ --checkpoint outputs/best_model.pt
python src/gradcam.py --checkpoint outputs/best_model.pt --image data/aeromonas_hydrophila/example.jpg
```

Key training arguments:

| Argument       | Meaning                                   | Default    |
|----------------|--------------------------------------------|-----------|
| `--data-dir`   | Path to `ImageFolder`-layout dataset        | `None`    |
| `--demo`       | Use synthetic demo data instead             | off       |
| `--model`      | `simple_cnn` or `transfer`                  | `transfer`|
| `--epochs`     | Training epochs                             | `10`      |
| `--batch-size` | Batch size                                  | `16`      |
| `--lr`         | Learning rate                               | `1e-3`    |
| `--out-dir`    | Where checkpoints/history are saved         | `outputs` |

## Possible extensions (next steps)

- **Severity grading, not just binary detection** — e.g. mild/moderate/
  severe hemorrhagic septicemia, which is closer to how the mortality and
  survival data in comparable challenge-trial studies is typically graded.
- **Link visual severity to treatment response** — e.g. track whether fish
  under a dietary immunostimulant regimen show visually faster lesion
  resolution over time, tying the vision pipeline back to the underlying
  wet-lab research question.
- **Two-stage detection**: first localize the fish in a tank/pond image
  (object detection), then classify the cropped region — needed for
  any real deployment where images aren't already cropped to a single fish.
- **Video/streaming input** for continuous tank monitoring rather than
  single still images.

## Author

Independent project — contact details omitted.
