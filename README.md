# PBMC count VAE

PyTorch implementation of a variational autoencoder for single-cell RNA sequencing. The model learns a low-dimensional representation of PBMC transcriptomes using a negative binomial observation model rather than a squared-error loss on normalized expression.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
scvae --output results
pytest -q
```

The training command downloads the public [PBMC3k dataset](https://scanpy.readthedocs.io/en/stable/api/scanpy.datasets.pbmc3k.html) through Scanpy on first use. CUDA is selected automatically when available; CPU is the default fallback.

## Model

![Model architecture](docs/architecture.svg)

For each cell, the encoder receives log-normalized expression and estimates the mean and diagonal variance of a Gaussian posterior. A reparameterized latent sample is decoded into gene proportions. Multiplying the proportions by the observed library size yields the negative binomial mean. Gene-specific inverse dispersion is learned jointly with the network.

The objective is the sum of the negative log likelihood and the KL divergence to a standard normal prior. KL weight increases linearly during the first 30 epochs. Model selection uses the validation negative ELBO at unit KL weight, estimated with five posterior samples.

## Experimental design

- Cells with fewer than 200 or at least 2,500 detected genes, or at least 5% mitochondrial counts, are excluded.
- Cells are split 70/15/15 into training, validation and test partitions. Gene prevalence filtering and highly variable gene selection use training cells only.
- Raw counts remain the reconstruction target. Normalization is confined to feature selection, encoder inputs and the PCA baseline.
- PCA is fitted on the same training cells and genes as the VAE, with matching latent dimensionality.
- Held-out evaluation reports negative ELBO, reconstruction loss, KL divergence and neighborhood trustworthiness. UMAP is fitted on training embeddings and applied to test cells.

## Outputs

| File | Contents |
|---|---|
| `model.pt` | Best model parameters and architecture |
| `config.json` | Run configuration |
| `metrics.json` | Held-out metrics |
| `history.csv`, `training.png` | Learning curves |
| `latent.csv`, `cells.csv`, `genes.txt` | Embeddings, split assignments and feature order |
| `embedding.png` | PCA and VAE UMAP projections colored by library size |

## Scope

PBMC3k is a single-donor experiment. The held-out split measures within-dataset generalization, not transfer across donors or sequencing platforms. The model conditions on observed library size and models only selected genes; it does not estimate a latent library-size distribution or correct batch effects. UMAP is exploratory, and trustworthiness measures local geometric preservation rather than cell-type identification. Numerical reproducibility can vary across devices and library versions.

## References

- Lopez et al. (2018). [Deep generative modeling for single-cell transcriptomics](https://doi.org/10.1038/s41592-018-0229-2). *Nature Methods*.
- Wolf et al. (2018). [SCANPY: large-scale single-cell gene expression data analysis](https://doi.org/10.1186/s13059-017-1382-0). *Genome Biology*.
