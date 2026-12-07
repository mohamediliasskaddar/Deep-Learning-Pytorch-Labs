# Lab 4: Generative Learning with PyTorch

This laboratory investigates three approaches to synthetic image generation: an
Auto-Encoder (AE), a Variational Auto-Encoder (VAE), and a Deep Convolutional
GAN (DCGAN). Both experiment groups were executed in a Jupyter notebook using
PyTorch on Google Colab.

## Overview

| Experiment | Generative model | Dataset |
|---|---|---|
| 1 | AE and VAE | MNIST |
| 2 | DCGAN | Abstract Art Gallery (2,872 images) |

The recorded environment used PyTorch 2.14, a Tesla T4 GPU, and seed 42 for
reproducibility.

## Files and execution

```text
lab4/
├── Lab4_AE_VAE_GAN.ipynb
├── deep-learning-lab-4.ipynb
├── README.md
└── outputs/
    ├── figures/
    ├── models/
    └── results.json
```

To repeat the experiments, open either notebook in Colab or Kaggle, select a
GPU runtime, and run all cells. MNIST is downloaded through `torchvision`; the
art dataset is loaded from `/kaggle/input` or with `kagglehub`. The complete
run takes roughly 25 minutes.

## Part A: MNIST reconstruction and latent generation

### Data split and network design

The 60,000 MNIST training examples were separated into 55,000 training images
and 5,000 validation images. The remaining 10,000 test images were reserved for
final evaluation. Pixel values were scaled to `[0, 1]`.

The AE and VAE both use dense 784 → 512 → 256 encoder/decoder paths and have
approximately 1.08 million parameters. The AE maps an image directly to a latent
vector of size *d*. The VAE instead predicts `μ` and `log σ²`, and uses
`z = μ + σ ⊙ ε`, where `ε ~ N(0, I)`.

- AE objective: sum-of-pixels binary cross-entropy, averaged across the batch.
- VAE objective: reconstruction BCE plus `β × KL(q(z|x) || N(0,I))`, with
  `β = 1`.
- Optimizer: Adam with batch size 128.

### Hyper-parameter search

The search evaluated latent dimensions *d* in `{8, 16, 32}` and learning rates
of `1e-3` and `3e-4` for five epochs per setting.

| Model / *d* | LR 1e-3 validation loss | LR 3e-4 validation loss |
|---|---:|---:|
| AE, 8 | 91.38 | 99.34 |
| AE, 16 | 76.22 | 86.12 |
| AE, 32 | **70.85** | 83.49 |
| VAE, 8 | 113.14 | 120.56 |
| VAE, 16 | **109.45** | 117.48 |
| VAE, 32 | 110.92 | 121.17 |

For final training, each model was trained for up to 30 epochs and checkpointed
at its best validation result:

| Model | Latent size | Learning rate | Best epoch |
|---|---:|---:|---:|
| AE | 32 | 1e-3 | 27 |
| VAE | 16 | 1e-3 | 29 |

### Test performance

| Model | Reconstruction BCE ↓ | KL | Total loss | MSE/pixel ↓ |
|---|---:|---:|---:|---:|
| AE | **58.73** | — | 58.73 | **0.0047** |
| VAE | 78.86 | 20.49 | 99.35 | 0.0128 |

The AE achieved the lower reconstruction error because it has no
regularization trade-off. The VAE was slightly blurrier but produced a more
structured latent distribution.

**Training and reconstruction analysis**

![Training curves](outputs/figures/p1_training_curves.png)

![MNIST reconstructions](outputs/figures/p1_reconstructions.png)

**Generation from random latent vectors**

![Prior sampling](outputs/figures/p1_generation_from_prior.png)

The VAE decoder turned random samples from `N(0,I)` into recognizable, though
imperfect, digits. Random vectors produced unstructured strokes in the AE,
showing that its latent space does not define a usable generative prior.

**Latent-space visualization**

![t-SNE latent codes](outputs/figures/p1_latent_tsne.png)

![Two-dimensional latent scatter](outputs/figures/p1_latent_2d_scatter.png)

![Two-dimensional latent manifold](outputs/figures/p1_latent_manifold.png)

Additional figures compare interpolation and per-dimension KL activity. Twelve
of the VAE's sixteen dimensions were active, using a mean KL greater than
0.1 nat. Its codes remained close to zero and mostly within `±4`, whereas AE
codes extended roughly from `-30` to `30`.

### Findings

1. The AE is stronger at compression and reconstruction, with BCE 58.73 versus
   78.86 for the VAE.
2. The VAE's KL term stabilized near 20 nats and regularized 12 of 16 latent
   dimensions into meaningful use.
3. t-SNE separated both latent spaces, but only the VAE concentrated samples
   around a normal prior suitable for sampling.
4. A larger learning rate was preferable during the short search. The AE
   continued improving with more latent dimensions, while the VAE benefited
   from saturation around 16 dimensions.

## Part B: Generative art with a DCGAN

### Dataset and preprocessing

The 2,872 images from the Abstract Art Gallery dataset were resized and
center-cropped to 64 × 64 pixels, normalized to `[-1, 1]`, and randomly
flipped horizontally. The in-memory data loader produced 44 batches of 64
images per epoch.

![Real art samples](outputs/figures/p2_real_samples.png)

### Architecture

- Generator: 3.58 million parameters, latent vector in R^100, transposed
  convolutions producing 4 → 8 → 16 → 32 → 64 pixel feature maps, BatchNorm,
  ReLU, and a final `Tanh`.
- Discriminator: 2.77 million parameters, four strided convolution blocks,
  BatchNorm, LeakyReLU with slope 0.2, and one output logit.
- Loss: `BCEWithLogitsLoss` with a non-saturating generator objective and
  one-sided real-label smoothing (0.9).
- Initialization: convolution weights `N(0,0.02)` and BatchNorm weights
  `N(1,0.02)`.
- Training: Adam for both networks at `lr=2e-4`, `β1=0.5`, `β2=0.999`,
  batch size 64, and 200 epochs.

### Dynamics and quality

![GAN loss curves](outputs/figures/p2_gan_losses.png)

| Epoch | Discriminator loss | Generator loss | D(real) | D(fake) after D update |
|---:|---:|---:|---:|---:|
| 1 | 1.204 | 11.05 | 0.690 | 0.002 |
| 50 | 0.726 | 3.85 | 0.734 | 0.049 |
| 100 | 0.673 | 4.11 | 0.759 | 0.059 |
| 150 | 0.834 | 3.97 | 0.744 | 0.087 |
| 200 | 0.479 | 4.03 | 0.840 | 0.041 |

Adversarial losses did not serve as a direct image-quality metric. Visual
inspection, discriminator probabilities, and Fréchet Inception Distance (FID)
provided a more useful evaluation.

![GAN training progress](outputs/figures/p2_training_progress.png)

![Real and generated comparison](outputs/figures/p2_real_vs_generated.png)

The generated pictures reproduced broad colors and brush-like textures, while
their fine details remained less coherent than the originals. Pixel-channel
means for generated images ranged from 0.515 to 0.629, compared with 0.473 to
0.580 for real images.

FID was 81.98 for real-versus-generated images, against 41.89 for real images
split into two halves and 314.52 for real-versus-random-noise references. This
places the generated distribution much closer to real data than to noise,
without perfectly matching it.

**Memorization check**

![Nearest neighbors](outputs/figures/p2_nearest_neighbours.png)

Each generated image was paired with its nearest real image by pixel L2
distance. Distances of 30.6–69.5 and visibly different pairs indicate that the
generator was composing new samples rather than copying the training set.
Latent interpolation and pixel histograms are available in
`p2_latent_interpolation.png` and `p2_pixel_histograms.png`.

## Personal synthesis

- PyTorch made it possible to organize experiments using `nn.Module`,
  `Dataset`, `DataLoader`, training/evaluation loops, GPU execution,
  checkpointing, and fixed seeds.
- The AE was highly effective for compression and reconstruction but its
  unbounded latent codes could not provide reliable sampling. The VAE added
  probabilistic encoding, the re-parameterization trick, and a KL regularizer,
  producing a continuous latent space at the cost of blurrier reconstructions.
- The GAN replaced likelihood/ELBO terms with an adversarial game. Its losses
  oscillated and therefore required visual inspection and FID, supported by
  discriminator probabilities.
- DCGAN stability depended on choices such as strided convolutions, BatchNorm,
  Adam with `β1=0.5`, and label smoothing. With limited data, visual quality
  and FID improved without memorizing the sample set.
- Overall, the three models solve generative learning differently: explicit
  compression with an AE, probabilistic latent modeling with a VAE, and
  implicit distribution learning with a GAN.

---

**Mohamed Iliass KADDAR**
