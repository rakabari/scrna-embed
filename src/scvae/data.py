from dataclasses import dataclass
import numpy as np
from scipy import sparse
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset


class CountDataset(Dataset):
    def __init__(self, counts):
        self.counts = sparse.csr_matrix(counts, dtype=np.float32)

    def __len__(self):
        return self.counts.shape[0]

    def __getitem__(self, index):
        return torch.from_numpy(self.counts[index].toarray().ravel())


@dataclass
class Prepared:
    counts: object
    obs: object
    genes: np.ndarray
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def prepare(seed, n_genes=2000):
    import scanpy as sc
    adata = sc.datasets.pbmc3k()
    adata.var_names_make_unique()
    adata.var['mt'] = adata.var_names.str.upper().str.startswith('MT-')
    sc.pp.calculate_qc_metrics(adata, qc_vars=['mt'], percent_top=None, inplace=True)
    adata = adata[(adata.obs.n_genes_by_counts >= 200) &
                  (adata.obs.n_genes_by_counts < 2500) &
                  (adata.obs.pct_counts_mt < 5)].copy()
    train, rest = train_test_split(np.arange(adata.n_obs), test_size=0.30, random_state=seed)
    val, test = train_test_split(rest, test_size=0.50, random_state=seed)
    eligible = np.asarray((adata.X[train] > 0).sum(axis=0)).ravel() >= 3
    adata = adata[:, eligible].copy()
    reference = adata[train].copy()
    sc.pp.normalize_total(reference, target_sum=1e4)
    sc.pp.log1p(reference)
    sc.pp.highly_variable_genes(reference, n_top_genes=min(n_genes, reference.n_vars), flavor='seurat')
    adata = adata[:, reference.var.highly_variable.to_numpy()].copy()
    counts = sparse.csr_matrix(adata.X, dtype=np.float32)
    if np.any(counts.data < 0) or not np.allclose(counts.data, np.round(counts.data)):
        raise ValueError('Expected nonnegative integer counts')
    return Prepared(counts, adata.obs.copy(), adata.var_names.to_numpy(), train, val, test)
