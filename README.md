# GARDEN

**Gradient Alignment with Residual Damping for Instance-Dependent Noisy Label Learning**  
Gaoxia Jiang, Jie Su, Jia Zhang, and Wenjian Wang · AAAI-27

![GARDEN overview, Figure 2 of the camera-ready paper](assets/garden-framework.png)

GARDEN adapts the last visual block of CLIP ViT-L/14 along with its post-layer normalization, visual projection, and a bias-free linear classifier. It then freezes CLIP and trains the classifier on cached, normalized features. The Gradient Alignment Score (GAS) compares each sample gradient with its observed-class prototype. Per-Sample Residual Damping (RD-PS) modifies gradients before mini-batch aggregation. Observed labels stay fixed throughout GARDEN training.

## Setup

Use Python 3.10 or later and Git. For GPU training, use a matching CUDA-enabled PyTorch and torchvision installation. The first run downloads CIFAR and the pretrained CLIP weights.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/self_test.py
```

## Run

Run from the repository root.

```bash
python scripts/run_main.py --config configs/cifar10_pdl_40.yaml --seed 1 --device cuda
python scripts/run_main.py --config configs/cifar100_cbl_60.yaml --seed 1 --device cuda
```

The 12 YAML files cover both CIFAR datasets with PDL and CBL at nominal noise rates of 20%, 40%, and 60%. Choose the corresponding file and set `--seed` for each run. Use `--data_root` or `--output_root` to change the default directories.

| Setting | CIFAR-10 | CIFAR-100 |
| --- | ---: | ---: |
| CLIP adaptation epochs | 5 | 20 |
| Frozen-feature training epochs | 95 | 80 |
| Prototype warm-up epochs | 5 | 5 |

During warm-up, classifier updates use cross-entropy while the prototype bank is built. Both stages save the final checkpoint. The official CIFAR test split is used to report accuracy.

- **PDL** uses class-specific random projections over incorrect classes. Per-image flip probabilities follow a normal distribution centered at the nominal noise rate, with standard deviation 0.1 and truncation to [0, 1].
- **CBL** trains an auxiliary ResNet-18 on the clean CIFAR training split for 100 epochs. Its temporally averaged predictions identify the most probable incorrect class for each image. The images with the highest such probabilities receive their candidate labels, for exactly the requested number of flips. The candidate scores are cached and reused across noise rates for the same dataset and seed.

Outputs are written to `results/garden/synthetic/<experiment>/seed<seed>/`. See `resolved_config.json` for the run settings, `phase2_summary.json` for final test accuracy, and `final_summary.json` for the realized noise rate and observed-label SHA-256 digest.
