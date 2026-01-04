import warnings
import os

# 1. Filter the "pkg_resources" warning from the 'outdated' library
warnings.filterwarnings("ignore", category=UserWarning, module="outdated")
warnings.filterwarnings("ignore", message=".*pkg_resources is deprecated.*")

# 2. Filter the "numpy" alignment warning from PyTorch/NumPy 2.x interaction
warnings.filterwarnings("ignore", message=".*align should be passed.*")
# -------------------------------------------------

import torch
import argparse
from .dataset import load_data
from .model import GraphSAGE
from .mapping import load_mapping

def predict_interaction(drug_a_idx, drug_b_idx, model_path="model_final.pt"):
    # 1. Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 2. Load Data & Mapping
    data, _ = load_data(device)
    id_map = load_mapping()
    
    # 3. Load Model
    model = GraphSAGE(data.num_nodes, hidden_channels=256).to(device)
    
    # Check if model exists
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file '{model_path}' not found. Did you run train.py?")

    if not torch.cuda.is_available():
        model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    else:
        model.load_state_dict(torch.load(model_path))
    model.eval()

    # 4. Run Inference
    with torch.no_grad():
        node_idx = torch.arange(data.num_nodes, device=device)
        z = model.encode(node_idx, data.edge_index)
        
        logit = (z[drug_a_idx] * z[drug_b_idx]).sum()
        probability = torch.sigmoid(logit).item()

    # 5. Get Real Names
    real_name_a = id_map.get(drug_a_idx, "Unknown")
    real_name_b = id_map.get(drug_b_idx, "Unknown")

    return probability, real_name_a, real_name_b

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("drug_a", type=int, help="ID of the first drug")
    parser.add_argument("drug_b", type=int, help="ID of the second drug")
    args = parser.parse_args()

    risk, name_a, name_b = predict_interaction(args.drug_a, args.drug_b)
    
    print("\n" + "="*40)
    print(f"🔬 POLYPHARM INTERACTION REPORT")
    print("="*40)
    print(f"Drug A: ID {args.drug_a}  (DrugBank: {name_a})")
    print(f"Drug B: ID {args.drug_b}  (DrugBank: {name_b})")
    print("-" * 40)
    print(f"Interaction Probability: {risk:.4f} ({risk*100:.2f}%)")
    
    # Contextualizing the Score
    if risk > 0.90:
        print("⚠️  CRITICAL RISK: Interaction highly likely.")
    elif risk > 0.75:
        print("🟠 HIGH RISK: Interaction suspected.")
    elif risk > 0.50:
        print("🟡 MODERATE RISK: Monitor patient.")
    else:
        print("✅  LOW RISK: No strong interaction detected.")
    print("="*40 + "\n")