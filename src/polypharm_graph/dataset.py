import torch
from ogb.linkproppred import PygLinkPropPredDataset
import os

def load_data(device):
    """
    Loads the OGB-DDI dataset.
    Includes a patch for PyTorch 2.6+ 'weights_only' security setting.
    """
    print(f"[DATA] Loading OGB-DDI dataset to {device}...")
    
    # --- PYTORCH 2.6 PATCH START ---
    # OGB uses complex pickles that newer PyTorch blocks by default.
    # We temporarily override torch.load to allow it.
    _original_load = torch.load
    
    def safe_load_wrapper(*args, **kwargs):
        if 'weights_only' not in kwargs:
            kwargs['weights_only'] = False
        return _original_load(*args, **kwargs)
    
    torch.load = safe_load_wrapper
    # --- PATCH END ---

    try:
        # Check if data exists, if not it will download
        dataset = PygLinkPropPredDataset(name='ogbl-ddi', root='data')
        data = dataset[0]
        split_edge = dataset.get_edge_split()
        
        print(f"   Nodes: {data.num_nodes}")
        print(f"   Edges: {data.num_edges}")
        
    finally:
        # Restore original safety check immediately after loading
        torch.load = _original_load

    return data.to(device), split_edge