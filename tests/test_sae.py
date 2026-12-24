import torch

from namerec.interp import Normalizer, TopKSAE, feature_token_table, reconstruction_stats, train_sae


def test_shapes_and_exact_sparsity():
    sae = TopKSAE(d_in=32, d_sae=128, k=8)
    x = torch.randn(10, 32)
    recon, acts = sae(x)
    assert recon.shape == (10, 32) and acts.shape == (10, 128)
    assert ((acts != 0).sum(-1) <= 8).all()
    assert (acts >= 0).all()


def test_decoder_rows_unit_norm_after_normalize():
    sae = TopKSAE(16, 64, 4)
    sae.W_dec.data *= 3.0
    sae.normalize_decoder()
    assert torch.allclose(sae.W_dec.norm(dim=1), torch.ones(64), atol=1e-5)


def test_training_reduces_error_on_sparse_synthetic_data():
    torch.manual_seed(0)
    dictionary = torch.nn.functional.normalize(torch.randn(40, 24), dim=1)
    codes = torch.zeros(600, 40)
    for i in range(600):
        codes[i, torch.randperm(40)[:3]] = torch.rand(3) + 0.5
    x = Normalizer(codes @ dictionary)(codes @ dictionary)
    sae = train_sae(x, d_sae=80, k=3, epochs=60, lr=3e-3, seed=0)
    stats = reconstruction_stats(sae, x)
    assert stats["l0_mean"] <= 3.0
    assert stats["fraction_variance_explained"] > 0.6
    untrained = reconstruction_stats(TopKSAE(24, 80, 3), x)
    assert stats["normalized_mse"] < untrained["normalized_mse"]


def test_training_is_seeded():
    x = torch.randn(64, 12)
    a = train_sae(x, 24, 4, 2, 1e-3, seed=3)
    b = train_sae(x, 24, 4, 2, 1e-3, seed=3)
    assert torch.equal(a.W_dec, b.W_dec)


def test_normalizer_roundtrip():
    x = torch.randn(20, 16) * 7
    n = Normalizer(x)
    assert torch.allclose(n.inverse(n(x)), x, atol=1e-5)
    assert abs(float(n(x).norm(dim=1).mean()) - 4.0) < 1e-3


def test_feature_token_precision():
    acts = torch.tensor([[1.0, 0.0], [2.0, 0.0], [0.5, 0.0], [0.0, 1.0]])
    recs = [{"tokens": ["parse", "a"]}, {"tokens": ["parse", "b"]}, {"tokens": ["free"]}, {"tokens": ["parse"]}]
    top = feature_token_table(acts, recs, 0, min_count=2)[0]
    assert top["token"] == "parse"
    assert top["precision"] == round(2 / 3, 4) and top["recall"] == round(2 / 3, 4)
    assert top["base_rate"] == 0.75
