import numpy as np
from scipy.sparse import csr_matrix
import torch
from scvae.data import CountDataset
from scvae.train import loader


def test_sparse_dataset_and_batching():
    counts = csr_matrix([[0, 2, 1], [4, 0, 0], [1, 1, 0]])
    ds = CountDataset(counts)
    assert len(ds) == 3
    torch.testing.assert_close(ds[0], torch.tensor([0., 2., 1.]))
    batches = list(loader(counts, 2))
    np.testing.assert_array_equal(torch.cat(batches).numpy(), counts.toarray())
