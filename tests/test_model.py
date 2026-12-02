import torch
from scvae.model import CountVAE, nb_log_prob, loss_terms


def test_nb_matches_torch_distribution():
    x = torch.tensor([[0., 2., 10.]])
    mu = torch.tensor([[1., 3., 5.]])
    theta = torch.tensor([.5, 2., 4.])
    expected = torch.distributions.NegativeBinomial(theta, logits=(mu / theta).log()).log_prob(x)
    torch.testing.assert_close(nb_log_prob(x, mu, theta), expected)


def test_decoder_conserves_library_size():
    model = CountVAE(4, hidden=8, latent=2).eval()
    x = torch.tensor([[0., 1., 2., 5.], [3., 0., 1., 1.]])
    mu, theta, loc, logvar = model(x, sample=False)
    torch.testing.assert_close(mu.sum(-1), x.sum(-1))
    assert loc.shape == logvar.shape == (2, 2)
    assert (theta > 0).all()


def test_backward_and_update():
    model = CountVAE(4, hidden=8, latent=2)
    x = torch.tensor([[0., 1., 2., 5.], [3., 0., 1., 1.]])
    opt = torch.optim.AdamW(model.parameters())
    before = model.loc.weight.detach().clone()
    rec, kl = loss_terms(x, model(x))
    (rec + kl).mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    opt.step()
    assert not torch.equal(before, model.loc.weight)
