# AI-Enhanced Landslide Deposition Prediction with DEM and GANs

[![Paper](https://img.shields.io/badge/Engineering%20Geology-Paper-2F6F9F)](https://doi.org/10.1016/j.enggeo.2026.108752)
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.enggeo.2026.108752-blue)](https://doi.org/10.1016/j.enggeo.2026.108752)
[![Volume](https://img.shields.io/badge/Engineering%20Geology-368%20%7C%20108752-6A5ACD)](https://www.sciencedirect.com/science/article/pii/S0013795226002115)

## Overview

This repository is the research companion to the study:

**AI-enhanced landslide deposition prediction: a novel framework integrating discrete element method and generative adversarial networks**

Cui, Y., Gong, C., Zheng, J., Wang, K., Han, J., Liu, W., and Zhou, Y. (2026). *Engineering Geology*, **368**, 108752.

[https://doi.org/10.1016/j.enggeo.2026.108752](https://doi.org/10.1016/j.enggeo.2026.108752)

The study reformulates landslide deposition prediction as a paired image-generation task. MatDEM is first used to generate physically interpretable pre- and post-failure landslide profiles. A conditional generative adversarial network then learns the mapping:

```text
pre-failure stratified landslide profile → post-failure deposition morphology
```

Two models are evaluated:

- **GAN-Pix2Pix**, used as the baseline image-to-image translation model;
- **GAN-Pix2Pix-PS**, an enhanced model incorporating perceptual and semantic losses.

The framework connects particle-scale numerical simulation with rapid data-driven prediction. It preserves physically meaningful material information through a color–physical-property mapping and evaluates the generated results using both image-quality metrics and engineering quantities, including runout distance and deposit thickness.

> **Terminology note:** In this repository, **DEM** denotes the **discrete element method**, not a digital elevation model.

## Core contribution

The principal contribution is a reproducible connection between:

**stochastic profile generation → particle-based landslide simulation → paired physical images → GAN surrogate prediction → engineering verification**

The GAN is constrained indirectly by physically generated training data and material encodings. The term *physics-constrained* therefore refers to the use of MatDEM-derived physical evolution and material attributes as supervision; it does not imply that differential-equation residuals are directly embedded in the neural-network loss.

## Framework

```mermaid
flowchart TD
    A["Automatic 2D profile generation"] --> B["Geometry quality control"]
    B --> C["MatDEM initialization and failure simulation"]
    C --> D["Paired pre- and post-failure images"]
    D --> E["GAN-Pix2Pix / GAN-Pix2Pix-PS"]
    E --> F["Predicted deposition morphology"]
    F --> G["Image and engineering evaluation"]
    G --> H["Field-case validation"]
```

The workflow is designed to accelerate repeated landslide-deposition simulations after the numerical database has been constructed. MatDEM supplies physically interpretable samples, while the trained GAN provides near-real-time surrogate predictions for new inputs that remain within the learned problem domain.

## Methodology

### 1. Automatic two-dimensional profile generation

An automatic profile-generation procedure is used to create geometrically varied two-dimensional landslide cross-sections. Each interface is represented by uniformly sampled points along the horizontal direction, while a rule-based stochastic procedure produces a generally monotonic downslope trend.

Automatic quality-control checks are applied to remove geometrically invalid or redundant profiles, including checks for:

- monotonicity along the downslope direction;
- intersections between stratigraphic interfaces;
- boundary consistency;
- duplicate or highly redundant geometries;
- numerical admissibility for subsequent MatDEM simulation.

The profile generator is intended for controlled database construction rather than exact reconstruction of arbitrary site-specific geometries. Strongly retrogressive, multi-lobed, or non-single-valued cross-sections fall outside its present assumptions.

### 2. MatDEM simulation and physical encoding

The numerical model is constructed as a two-dimensional, three-layer stratified slope within an approximately 80 m × 200 m domain. The average particle diameter is 0.5 m.

Failure is not imposed through a predefined geometric slip surface. Instead, shear localization develops through material-strength contrasts, contact failure, spring breakage, and stress redistribution. The resulting interlayer shear zone acts as an equivalent basal sliding interface in the discrete-element representation.

Each material is assigned a distinct color so that the simulation images retain physical meaning during GAN training.

| Material | Density (g/cm³) | Friction coefficient | Compressive strength (kPa) | Tensile strength (kPa) | Poisson's ratio | Young's modulus (MPa) | Color |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Soil 1 | 1.9 | 0.3 | 15 | 5 | 0.25 | 30 | Red |
| Soil 2 | 2.0 | 0.4 | 50 | 20 | 0.25 | 40 | Green |
| Soil 3 | 2.1 | 0.5 | 100 | 30 | 0.30 | 50 | Yellow |
| Soil 4 | 2.6 | 0.6 | 900 | 300 | 0.35 | 1000 | Blue |

Soil 4 is used as the quasi-rigid basal layer. The two upper layers are selected from Soil 1, Soil 2, and Soil 3, producing six representative stratigraphic configurations.

### 3. Paired landslide-image database

For each generated profile, MatDEM produces:

- a **pre-failure image**, used as the GAN input;
- a **post-failure deposition image**, used as the supervised target.

The database contains six stratigraphic scenarios, with 250 paired samples generated for each scenario.

| Dataset item | Value |
| --- | ---: |
| Stratigraphic scenarios | 6 |
| Paired samples per scenario | 250 |
| Total paired samples | 1,500 |
| Total pre- and post-failure images | 3,000 |
| Network image size | 1024 × 512 pixels |
| Training / validation / test split | 70% / 10% / 20% |
| Training / validation / test pairs | 1,050 / 150 / 300 |

Lanczos interpolation is used to resize the numerical images. Random horizontal and vertical flips are applied during training to increase sample diversity.

### 4. GAN-Pix2Pix and GAN-Pix2Pix-PS

The baseline model learns a conditional mapping between paired pre- and post-failure images. The enhanced GAN-Pix2Pix-PS model adds two complementary objectives:

- **Perceptual loss** uses high-level features from a pretrained VGG-16 network to retain fine-scale texture, material boundaries, and depositional-edge details.
- **Semantic loss** uses a pretrained DeepLabv3 network to promote consistency in large-scale geological structures, including landslide shape, runout extent, layer contacts, and deposit thickness.

The enhanced generator objective combines:

- adversarial loss;
- feature-matching loss;
- perceptual loss;
- semantic loss.

The additional losses are intended to balance pixel-level accuracy, perceptual fidelity, and geological structural consistency.

## Experimental settings

The principal settings reported in the paper are summarized below.

| Item | Setting |
| --- | --- |
| Optimizer | Adam |
| Initial learning rate | 0.0002 |
| Momentum / β₁ | 0.5 |
| Fixed-learning-rate stage | First 500 iterations |
| Linear-decay stage | Following 500 iterations |
| Total training iterations | 1,000 |
| Generator channel size during testing | 64 |
| Test samples | 300 |
| Mixed-precision acceleration | NVIDIA Apex |
| CPU | Intel Core i5-13400 |
| GPU | NVIDIA GeForce RTX 4060 |
| Operating system | Windows 11 |

Generator and discriminator loss curves are used to assess optimization stability. Because multi-term adversarial loss does not necessarily track output quality monotonically, validation IoU is used as a more task-relevant indicator of spatial generalization during training.

## Evaluation framework

The generated deposits are evaluated from complementary perspectives.

| Metric | Evaluation target |
| --- | --- |
| FID | Distribution-level perceptual similarity between generated and reference images |
| PSNR | Pixel-level reconstruction fidelity |
| SSIM | Structural and visual similarity |
| IoU | Spatial overlap of predicted and MatDEM-derived deposition extents |
| MAE | Absolute error in engineering quantities |
| RMSE | Error magnitude and sensitivity to larger deviations |
| Runout distance | Engineering consistency of predicted landslide displacement |
| Deposit thickness | Engineering consistency of the final accumulation morphology |

Image similarity alone is not treated as sufficient evidence of physical accuracy. Runout distance and deposit thickness are included to verify whether visually realistic predictions also retain engineering meaning.

## Main results

### Model comparison

| Metric | GAN-Pix2Pix | GAN-Pix2Pix-PS | Relative change |
| --- | ---: | ---: | ---: |
| Mean SSIM | 0.881 | **0.932** | +5.7% |
| Mean PSNR (dB) | 52.343 | **59.411** | +13.5% |
| FID | 20.816 | **9.013** | −56.7% |
| Mean IoU | 0.915 | **0.967** | +5.6% |

Across the six stratigraphic scenarios, the improved model produces PSNR values above 55 dB, SSIM values above 0.9, and IoU values above 0.96. Median IoU values are approximately 0.97–0.98, indicating strong agreement between GAN-predicted deposition areas and MatDEM reference results.

### Engineering case validation

Two field cases are used to assess engineering applicability:

- **Case A:** the 2023 Shiban landslide in Leshan, Sichuan Province, China;
- **Case B:** a high-position landslide in northwestern Guizhou Province, China.

| Case | Quantity | MatDEM | GAN-Pix2Pix-PS | Field measurement | GAN–MatDEM error | GAN–field error |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Shiban | Runout distance (m) | 110.63 | 107.84 | 116.83 | 2.5% | 7.7% |
| Shiban | Mean deposit thickness (m) | 6.41 | 6.73 | 7.46 | 5.0% | 9.8% |
| Guizhou | Runout distance (m) | — | 151.84 | 141.11 | 5.67% | 7.6% |
| Guizhou | Mean deposit thickness (m) | — | 16.82 | 14.63 | 8.03% | 14.9% |

For the Shiban case, the predicted image reaches a PSNR of 53.927 dB and an SSIM of 0.872 relative to the MatDEM result. The runout-distance and deposit-thickness errors relative to field measurements remain below 10%.

### Computational efficiency

Under the same workstation environment, the Shiban-case comparison reports:

| Method | Single-case computation time |
| --- | ---: |
| MatDEM | 226 s |
| GAN-Pix2Pix-PS | 0.11 s |
| Reported acceleration | **2054×** |

The acceleration applies to inference after the paired numerical database has been generated and the model has been trained. It should not be interpreted as eliminating the initial cost of MatDEM database construction.

## Recommended repository structure

A practical public release can be organized as follows:

```text
GAN-Pix2Pix-PS-Landslide/
│
├── assets/
│   └── framework.png
│
├── configs/
│   ├── gan_pix2pix.yaml
│   └── gan_pix2pix_ps.yaml
│
├── data/
│   ├── examples/
│   ├── manifests/
│   └── README.md
│
├── matdem/
│   ├── profile_generation/
│   ├── simulation/
│   └── README.md
│
├── models/
│   ├── networks/
│   ├── losses/
│   └── gan_pix2pix_ps.py
│
├── scripts/
│   ├── prepare_pairs.py
│   ├── train.py
│   ├── test.py
│   ├── evaluate_images.py
│   └── evaluate_engineering.py
│
├── checkpoints/
├── results/
├── requirements.txt
├── LICENSE
└── README.md
```

Directory and script names should be kept consistent with the actual release. Remove any entry that is not publicly supplied rather than leaving a broken path in the documentation.

## Recommended data organization

Paired samples should use identical file stems so that input–target correspondence can be verified deterministically.

```text
data/paired/
├── train/
│   ├── pre/
│   └── post/
├── val/
│   ├── pre/
│   └── post/
└── test/
    ├── pre/
    └── post/
```

Example pairing:

```text
train/pre/scenario_01_sample_0001.png
train/post/scenario_01_sample_0001.png
```

A manifest file is recommended for recording:

- sample identifier;
- stratigraphic scenario;
- upper- and middle-layer materials;
- pre-failure image path;
- post-failure image path;
- split assignment;
- MatDEM parameter set;
- geometry-quality-control status.

## Recommended environment

The deep-learning workflow requires a Python environment with PyTorch and common image-processing packages. A representative environment can be created using:

```bash
conda create -n gan_landslide python=3.9
conda activate gan_landslide

pip install torch torchvision
pip install numpy scipy pandas pillow opencv-python scikit-image matplotlib tqdm
pip install pytorch-fid
```

NVIDIA Apex is optional and is required only when reproducing the mixed-precision implementation reported in the paper. Install a version compatible with the local PyTorch and CUDA environment.

MatDEM is a separate numerical-simulation dependency used to generate the paired physical database. Its installation, licensing, and execution environment are not managed by the Python environment above.

## Reproducibility requirements

An end-to-end reproduction package should include, at minimum:

- the automatic two-dimensional profile generator;
- geometry-quality-control procedures;
- MatDEM model-construction and batch-simulation scripts, or sufficient derived paired samples;
- a deterministic split manifest;
- GAN-Pix2Pix and GAN-Pix2Pix-PS network definitions;
- perceptual- and semantic-loss implementations;
- training and inference scripts;
- evaluation code for FID, PSNR, SSIM, IoU, MAE, and RMSE;
- engineering-parameter extraction for runout distance and deposit thickness;
- exact dependency versions and model configurations;
- representative inputs, outputs, and checkpoints where redistribution is permitted.

If only part of this material is released, the repository should be described as a **paper companion or partial implementation release**, rather than as a complete end-to-end reproduction package.

## Scope and limitations

- The training database contains simplified two-dimensional, stratified, and comparatively homogeneous MatDEM scenarios. Real landslides may involve stronger geological, hydrological, structural, and triggering heterogeneity.
- The model is reliable only within the domain represented by the training samples. Application to unseen material systems, extreme scales, or substantially different slope geometries requires additional calibration and validation.
- Field observations may be incomplete or uncertain. Future work should examine incomplete-input robustness, data interpolation, multi-source fusion, and predictive uncertainty.
- Extension to three dimensions mainly increases the cost of numerical database construction. The surrogate-inference advantage can remain, but the data-generation bottleneck becomes substantially larger.
- The framework predicts deposition morphology and associated engineering quantities; it does not replace comprehensive site investigation, parameter calibration, or professional engineering judgment.

## Code and data availability

The associated paper states that the implementation is intended to be publicly available through:

[https://github.com/gongcxccc/GAN-Pix2Pix-PS-Landslide](https://github.com/gongcxccc/GAN-Pix2Pix-PS-Landslide)

The complete numerical database and field-case materials are available from the authors upon reasonable request, subject to data ownership, software licensing, and redistribution constraints.

Users should clearly distinguish among:

- original MatDEM simulation inputs;
- derived paired images;
- trained model checkpoints;
- field-observation materials;
- figures and tables reproduced from the published article.

Each category may be subject to different licensing or sharing conditions.

## Citation

If this repository or framework is useful for your research, please cite:

> Cui, Y., Gong, C., Zheng, J., Wang, K., Han, J., Liu, W., and Zhou, Y. (2026). AI-enhanced landslide deposition prediction: a novel framework integrating discrete element method and generative adversarial networks. *Engineering Geology*, 368, 108752. https://doi.org/10.1016/j.enggeo.2026.108752

```bibtex
@article{cui2026ai,
  title   = {AI-enhanced landslide deposition prediction: a novel framework integrating discrete element method and generative adversarial networks},
  author  = {Cui, Yulong and Gong, Chenxuan and Zheng, Jun and Wang, Kuanjun and Han, Ju and Liu, Weiwei and Zhou, Yuqi},
  journal = {Engineering Geology},
  volume  = {368},
  pages   = {108752},
  year    = {2026},
  doi     = {10.1016/j.enggeo.2026.108752},
  url     = {https://doi.org/10.1016/j.enggeo.2026.108752}
}
```

## License

The software license should be stated explicitly in a root-level `LICENSE` file before public release. MatDEM, pretrained networks, field data, and other third-party materials retain their respective licenses and terms of use.

## Contact

For questions about the framework, data access, or implementation, please open a GitHub issue or contact the corresponding author listed in the published paper.
