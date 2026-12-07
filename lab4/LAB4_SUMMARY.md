# Lab 4 Summary Report

## What I learned

Lab 4 introduced practical deep-generative modeling with PyTorch through three
different approaches. I learned to organize models as `nn.Module` components,
prepare MNIST and art-image datasets with `Dataset` and `DataLoader`, move
training to a GPU, checkpoint the best validation state, and make experiments
reproducible with a fixed seed.

The AE experiments showed that direct reconstruction is well suited to
compression, while an unstructured latent space is not reliable for generating
new samples. The VAE improved this limitation by introducing a probabilistic
encoder, posterior sampling through the re-parameterization trick, and a KL
regularizer. The resulting latent space was continuous and close to `N(0,I)`,
allowing random sampling and interpolation, although reconstruction was less
sharp. This illustrated the reconstruction-versus-regularization trade-off and
showed why validation data should guide model selection rather than test data.

The DCGAN experiments demonstrated adversarial learning in a practical image
setting. The generator and discriminator had to be tuned as a coupled system,
and conventional DCGAN practices—strided convolutions, BatchNorm, Adam with
`β1=0.5`, and label smoothing—supported stable training. Because adversarial
loss values do not directly measure visual quality, I also compared generated
and real image distributions, sampled training progress, and calculated FID
with real-real and real-noise reference values.

## Main conclusions

- An AE reconstructs data effectively but is primarily a compressor rather than
  a model of the data distribution.
- A VAE balances reconstruction and KL regularization, making latent codes
  suitable for sampling and producing compact, interpretable latent structure.
- A GAN can learn visually plausible and varied samples through a discriminator
  game, but it is harder to monitor and stabilize than the two auto-encoders.
- The experiments confirmed that multiple evidence sources are needed:
  numerical losses, latent-space plots, generated samples, FID, and
  memorization checks.
- Among these three families, the VAE is the most explicit probabilistic
  latent model, the GAN is an implicit distribution learner, and the AE is
  mainly a reconstruction-based representation learner.
