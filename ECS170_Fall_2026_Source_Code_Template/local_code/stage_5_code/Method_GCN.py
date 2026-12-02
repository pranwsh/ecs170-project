"""Two-layer graph convolutional network shared by Cora, CiteSeer and PubMed."""

import torch
from torch import nn

from local_code.base_class.method import method


class Method_GCN(method, nn.Module):
    """H = ReLU(A X W1), logits = A H W2, where A is the normalized adjacency from the loader."""

    def __init__(self, input_dim, class_count, mName='gcn', mDescription='Two-layer GCN',
                 *, hidden_dim=16, dropout=0.5, seed=2):
        method.__init__(self, mName, mDescription)
        nn.Module.__init__(self)
        # seed before the layers get built so the same seed gives the same starting weights
        torch.manual_seed(seed)
        self.seed = seed
        self.input_dim, self.class_count, self.hidden_dim = input_dim, class_count, hidden_dim
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, class_count)
        self.dropout = nn.Dropout(dropout)

    def embed(self, features, adjacency):
        """Return (N, H) node embeddings. Call model.eval() first to turn dropout off."""
        return torch.relu(torch.sparse.mm(adjacency, self.layer1(self.dropout(features))))

    def forward(self, features, adjacency):
        """Return (N, C) raw class scores for every node; cross-entropy applies the softmax."""
        hidden = self.dropout(self.embed(features, adjacency))
        return torch.sparse.mm(adjacency, self.layer2(hidden))

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def run(self, *args, **kwargs):
        # full-graph training lives in the shared Stage 5 runner, this class just defines the layers
        raise NotImplementedError('train this model through the shared Stage 5 training pipeline')
