import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

class GraphSAGE(torch.nn.Module):
    def __init__(self, num_nodes, hidden_channels=256, dropout=0.5):
        super().__init__()
        
        # 1. Learnable Node Embeddings (Since OGB-DDI has no features)
        self.emb = nn.Embedding(num_nodes, hidden_channels)
        # Xavier Init is crucial for starting convergence
        nn.init.xavier_uniform_(self.emb.weight)
        
        # 2. Encoder Layers
        self.conv1 = SAGEConv(hidden_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels)
        
        self.dropout = nn.Dropout(dropout)

    def encode(self, x, edge_index):
        # Lookup features
        x = self.emb(x)
        
        # Layer 1
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        
        # Layer 2
        x = self.conv2(x, edge_index)
        return x 

    def decode(self, z, pos_edge_index, neg_edge_index):
        """
        Predicts link probability for positive and negative edges.
        """
        edge_index = torch.cat([pos_edge_index, neg_edge_index], dim=-1)
        src, dst = edge_index
        
        # Dot Product Interaction
        logits = (z[src] * z[dst]).sum(dim=-1)
        return logits