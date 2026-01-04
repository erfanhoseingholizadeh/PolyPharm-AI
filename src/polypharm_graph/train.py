import torch
import torch.nn.functional as F
from torch_geometric.utils import negative_sampling
from sklearn.metrics import roc_auc_score
import numpy as np
import random
import matplotlib.pyplot as plt
import os

# Import modules from current package
from .dataset import load_data
from .model import GraphSAGE

# --- CONFIGURATION ---
SEED = 300
LR = 0.005
EPOCHS = 100
HIDDEN_DIM = 256

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def main():
    set_seed(SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INIT] Device: {device} | Seed: {SEED}")

    # 1. Load Data
    data, split_edge = load_data(device)

    # 2. Setup Model
    model = GraphSAGE(data.num_nodes, HIDDEN_DIM).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)

    # Prepare Edges
    train_edge = split_edge['train']['edge'].t().to(device)
    valid_edge = split_edge['valid']['edge'].t().to(device)
    valid_edge_neg = split_edge['valid']['edge_neg'].t().to(device)

    # Metrics Storage
    history = {'loss': [], 'train_auc': [], 'val_auc': [], 'epochs': []}

    print(f"\n[TRAIN] Starting training for {EPOCHS} epochs...")
    
    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        
        # Forward Pass
        node_idx = torch.arange(data.num_nodes, device=device)
        z = model.encode(node_idx, train_edge)

        # Sample Negatives (1:1 ratio with positives)
        neg_edge = negative_sampling(train_edge, num_nodes=data.num_nodes, 
                                   num_neg_samples=train_edge.size(1))
        
        # Loss Calculation
        logits = model.decode(z, train_edge, neg_edge)
        labels = torch.cat([torch.ones(train_edge.size(1)), torch.zeros(neg_edge.size(1))]).to(device)
        
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        loss.backward()
        optimizer.step()

        # Validation (Every 5 epochs)
        if epoch % 5 == 0:
            model.eval()
            with torch.no_grad():
                # Re-encode for inference
                z = model.encode(node_idx, train_edge)
                
                # Validation AUC
                pos_valid = (z[valid_edge[0]] * z[valid_edge[1]]).sum(dim=-1).sigmoid()
                neg_valid = (z[valid_edge_neg[0]] * z[valid_edge_neg[1]]).sum(dim=-1).sigmoid()
                
                y_true = torch.cat([torch.ones_like(pos_valid), torch.zeros_like(neg_valid)]).cpu()
                y_pred = torch.cat([pos_valid, neg_valid]).cpu()
                val_auc = roc_auc_score(y_true, y_pred)
                
                # Train AUC (Quick check)
                y_true_train = labels.cpu()
                y_pred_train = logits.sigmoid().cpu()
                train_auc = roc_auc_score(y_true_train, y_pred_train)

                # Store
                history['epochs'].append(epoch)
                history['loss'].append(loss.item())
                history['train_auc'].append(train_auc)
                history['val_auc'].append(val_auc)

                print(f"Epoch {epoch:03d} | Loss: {loss:.4f} | Train AUC: {train_auc:.4f} | Val AUC: {val_auc:.4f}")

    # 3. Plotting Results
    print("\n[RESULT] Plotting Learning Curves...")
    plt.figure(figsize=(12, 5))
    
    # Loss Plot
    plt.subplot(1, 2, 1)
    plt.plot(history['epochs'], history['loss'], label='Train Loss', color='red', marker='o')
    plt.title('Training Loss')
    plt.xlabel('Epochs')
    plt.grid(True, alpha=0.3)
    plt.legend()

    # AUC Plot
    plt.subplot(1, 2, 2)
    plt.plot(history['epochs'], history['train_auc'], label='Train AUC', linestyle='--', color='blue')
    plt.plot(history['epochs'], history['val_auc'], label='Val AUC', linewidth=2, color='orange')
    plt.title('Train vs Val AUC')
    plt.xlabel('Epochs')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('training_results.png')
    print("[DONE] Results saved to 'training_results.png'")

    # Save the Model
    torch.save(model.state_dict(), "model_final.pt")
    print("[DONE] Model weights saved to 'model_final.pt'")

if __name__ == "__main__":
    main()