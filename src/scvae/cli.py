import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import trustworthiness
import torch

from .data import prepare
from .train import epoch, fit, loader, seed_everything


def evaluate(model, data, config, device, output, history, best_epoch):
    model.eval()
    with torch.no_grad():
        z = np.concatenate([model.encode(x.to(device))[0].cpu().numpy()
                            for x in loader(data.counts, config.batch_size)])
    x = data.counts.toarray()
    normalized = np.log1p(1e4 * x / np.maximum(x.sum(1, keepdims=True), 1))
    pca = PCA(n_components=config.latent, random_state=config.seed)
    pca.fit(normalized[data.train])
    pcs = pca.transform(normalized)
    test = data.test
    seed_everything(config.seed + 1)
    metrics = epoch(model, loader(data.counts[test], config.batch_size), device, mc_samples=20)
    metrics.update({'best_epoch': best_epoch, 'n_cells': len(x), 'n_genes': x.shape[1],
                    'test_cells': len(test), 'vae_trustworthiness': float(trustworthiness(normalized[test], z[test], n_neighbors=10)),
                    'pca_trustworthiness': float(trustworthiness(normalized[test], pcs[test], n_neighbors=10))})
    (output / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    frame = pd.DataFrame(history)
    frame.to_csv(output / 'history.csv', index=False)
    split = np.full(len(x), 'train', dtype=object)
    split[data.val], split[test] = 'validation', 'test'
    obs = data.obs.copy()
    obs['split'] = split
    obs.to_csv(output / 'cells.csv')
    pd.DataFrame(z, index=obs.index).to_csv(output / 'latent.csv')
    np.savetxt(output / 'genes.txt', data.genes, fmt='%s')
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout='constrained')
    for ax, key, label in zip(axes, ['nelbo', 'kl'], ['Negative ELBO / cell', 'KL / cell']):
        for name in ['train', 'val']:
            ax.plot(frame.epoch, frame[f'{name}_{key}'], label=name)
        ax.axvline(best_epoch, color='0.5', linestyle=':', label='checkpoint')
        ax.set(xlabel='Epoch', ylabel=label)
        ax.legend(frameon=False)
    fig.savefig(output / 'training.png', dpi=180)
    plt.close(fig)
    import umap
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout='constrained')
    for ax, values, title in zip(axes, [pcs, z], ['PCA', 'Count VAE']):
        reducer = umap.UMAP(n_neighbors=15, min_dist=.3, random_state=config.seed)
        reducer.fit(values[data.train])
        coords = reducer.transform(values[test])
        points = ax.scatter(*coords.T, c=np.log1p(data.obs.total_counts.to_numpy()[test]), s=9, cmap='viridis', rasterized=True)
        ax.set(title=title, xlabel='UMAP 1', ylabel='UMAP 2')
    fig.colorbar(points, ax=axes, label='log(1 + total UMI count)')
    fig.savefig(output / 'embedding.png', dpi=180)
    plt.close(fig)
    return metrics


def main():
    parser = argparse.ArgumentParser(description='Fit a count VAE to PBMC3k')
    parser.add_argument('--output', type=Path, default=Path('results'))
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--latent', type=int, default=10)
    parser.add_argument('--genes', type=int, default=2000)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--warmup', type=int, default=30)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.hidden, args.genes, args.patience, args.latent) < 1 or args.lr <= 0 or args.warmup < 0:
        parser.error('Invalid training configuration')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)
    if device.type == 'cpu':
        torch.set_num_threads(min(4, torch.get_num_threads()))
    data = prepare(args.seed, args.genes)
    if args.latent > min(len(data.train), data.counts.shape[1]):
        parser.error('Latent dimension exceeds PCA rank')
    (args.output / 'config.json').write_text(json.dumps({**vars(args), 'output': str(args.output), 'resolved_device': str(device)}, indent=2) + '\n')
    model, history, best = fit(data, args, device, args.output)
    print(json.dumps(evaluate(model, data, args, device, args.output, history, best), indent=2))


if __name__ == '__main__':
    main()
