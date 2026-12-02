import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from .data import CountDataset
from .model import CountVAE, loss_terms


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def loader(counts, batch_size, shuffle=False, seed=0):
    return DataLoader(CountDataset(counts), batch_size=batch_size, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed))


def epoch(model, batches, device, beta=1., optimizer=None, mc_samples=1):
    training = optimizer is not None
    model.train(training)
    totals = np.zeros(2)
    n = 0
    with torch.set_grad_enabled(training):
        for x in batches:
            x = x.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            terms = [loss_terms(x, model(x)) for _ in range(mc_samples)]
            rec, kl = (torch.stack(v).mean(0) for v in zip(*terms))
            loss = (rec + beta * kl).mean()
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
                optimizer.step()
            totals += [rec.detach().sum().item(), kl.detach().sum().item()]
            n += len(x)
    rec, kl = totals / n
    return {'reconstruction': float(rec), 'kl': float(kl), 'nelbo': float(rec + kl)}


def fit(data, config, device, output):
    model = CountVAE(data.counts.shape[1], config.hidden, config.latent).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=config.lr)
    train = loader(data.counts[data.train], config.batch_size, True, config.seed)
    val = loader(data.counts[data.val], config.batch_size)
    best, stale, history = float('inf'), 0, []
    for step in range(1, config.epochs + 1):
        beta = min(1., step / max(1, config.warmup))
        tr = epoch(model, train, device, beta, opt)
        va = epoch(model, val, device, mc_samples=5)
        history.append({'epoch': step, 'beta': beta, **{'train_'+k:v for k,v in tr.items()},
                        **{'val_'+k:v for k,v in va.items()}})
        print(f"epoch {step:03d}  train {tr['nelbo']:.2f}  val {va['nelbo']:.2f}  beta {beta:.2f}")
        if va['nelbo'] < best:
            best, stale = va['nelbo'], 0
            torch.save({'state_dict': model.state_dict(), 'n_genes': data.counts.shape[1],
                        'hidden': config.hidden, 'latent': config.latent, 'epoch': step}, output / 'model.pt')
        elif beta == 1:
            stale += 1
            if stale >= config.patience:
                break
    checkpoint = torch.load(output / 'model.pt', map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['state_dict'])
    return model, history, checkpoint['epoch']
