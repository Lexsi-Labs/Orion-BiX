import torch

from orion_bix.model.embedding import ColEmbedding


def test_feature_shuffle_embeddings_align_with_shuffled_features():
    torch.manual_seed(0)
    embedder = ColEmbedding(
        embed_dim=8,
        num_blocks=1,
        nhead=2,
        dim_feedforward=16,
        num_inds=4,
        reserve_cls_tokens=2,
    )
    embedder.eval()

    X = torch.randn(1, 5, 3)
    patterns = [[2, 0, 1], [1, 2, 0]]
    X0 = X[:, :, patterns[0]]
    X1 = X[:, :, patterns[1]]

    with torch.no_grad():
        direct = embedder(X1, feature_shuffles=None)
        batched = embedder(torch.cat([X0, X1], dim=0), feature_shuffles=patterns)

    torch.testing.assert_close(batched[1], direct[0], atol=1e-5, rtol=1e-5)
