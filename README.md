# PolyPharm AI 🧬

### Predictive Toxicology Engine using GraphSAGE

**PolyPharm AI** is a clinical decision support system (CDSS) designed to predict potential adverse **drug–drug interactions (DDIs)**. Unlike traditional database lookups, this system uses **Deep Graph Learning (GraphSAGE)** to infer interaction probabilities from network topology, enabling prediction of interactions that may not yet be explicitly documented in standard medical registries.

---

## 📖 Table of Contents

* [Background & Motivation](#-background--motivation)
* [System Architecture](#-system-architecture)
* [Quick Start](#-quick-start)
* [Advanced Usage (Retraining)](#-advanced-usage-retraining)
* [Project Structure](#-project-structure)
* [Guardrail Protocol](#-guardrail-protocol)
* [Performance](#-performance)
* [License & Legal](#-license--legal)

---

## 🧪 Background & Motivation

### The Problem

Polypharmacy—the simultaneous use of multiple drugs—is increasing, particularly among elderly and multi-morbid populations. Standard interaction checkers rely on static lists of known interacting pairs. These lists are often incomplete and fail to capture complex, higher-order biochemical and pathway-level effects.

### The Solution

By modeling drugs as nodes in a graph and their interactions as edges, we can apply **Graph Neural Networks (GNNs)** to learn latent interaction patterns.

This project uses **GraphSAGE (Graph Sample and Aggregate)**, an *inductive* learning framework that generates low-dimensional vector embeddings for each drug.

* **Hypothesis:** Drugs with similar interaction profiles will have embeddings that are close in vector space.
* **Mechanism:** The probability of an interaction between drug *A* and drug *B* is computed as:

```math
P(Interaction) = \sigma(z_u^\top z_v)
```

where (z_u) and (z_v) are the learned embeddings of the two drugs and (\sigma) is the sigmoid function.

---

## 🏗 System Architecture

The system is composed of three layers:

### 1. Graph Engine (Backend)

* **Dataset:** OGB-DDI (Open Graph Benchmark), derived from DrugBank

  * ~4,000 drug nodes
  * ~2 million interaction edges
* **Model:** GraphSAGE

  * 2 convolutional layers
  * 256 hidden channels
  * Xavier initialization
* **Training:**

  * Negative sampling loss
  * Distinguishes true interactions from randomly sampled non-interacting pairs

### 2. Guardrail Layer (Safety)

A hybrid **AI + rule-based** safety mechanism.

* Before displaying a model prediction, a **local CSV registry** of *Safe Overrides* is queried
* Allows clinicians to whitelist drug combinations that are known to be safe but may be falsely flagged by the model
* Designed for transparency, easy version control, and auditability
* Reduces false positives in real clinical workflows

### 3. Interface (Frontend)

* Built with **Streamlit**
* Zero-distraction UI
* Fixed status footer
* Real-time inference

---

## ⚡ Quick Start

This repository ships with **pre-trained model weights** and a **drug dictionary**, allowing immediate use.

### 1. Clone & Install

```bash
git clone https://github.com/YourUsername/polypharm-graph.git
cd polypharm-graph

# Install dependencies in editable mode
pip install -e .
```

### 2. Run the Interface

```bash
streamlit run src/frontend/app.py
```

Then open your browser at:

```
http://localhost:8501
```

---

## 🛠 Advanced Usage (Retraining)

Only follow these steps if you want to reproduce training results or update the underlying data.

### 1. Rebuild the Drug Dictionary

Refresh drug name mappings from PubChem:

```bash
python -m src.polypharm_graph.build_dictionary
```

### 2. Train the Model

Retrain GraphSAGE on the OGB-DDI dataset:

```bash
python -m src.polypharm_graph.train
```

* Output: overwrites `model_final.pt` with new weights

### 3. CLI Risk Scanner

Scan random drug pairs directly from the terminal:

```bash
python -m src.polypharm_graph.scan
```

---

## 📂 Project Structure
```text
polypharm-graph/
├── data/
│   ├── drug_names.csv          # DrugBank ID → name mapping
│   ├── guardrails.db           # SQLite safety database
│   └── ogbl_ddi/               # OGB-DDI dataset files
├── src/
│   ├── frontend/
│   │   └── app.py              # Streamlit dashboard
│   └── polypharm_graph/
│       ├── model.py            # GraphSAGE architecture
│       ├── train.py            # Training & validation loop
│       ├── dataset.py          # OGB loading & PyTorch patching
│       ├── guardrails.py       # SQLite safety wrapper
│       ├── mapping.py
│       ├── predict.py
│       └── build_dictionary.py # PubChem API scraper
├── model_final.pt              # Pretrained model weights
├── pyproject.toml              # Project configuration
├── LICENSE                     # CC BY-NC 4.0
└── README.md                   # Documentation
```

---

## 🛡 Guardrail Protocol

In medical AI, a pure *black-box* model is insufficient. PolyPharm AI implements a **Human-in-the-Loop** verification mechanism.

**Scenario**

* The AI predicts a 95% interaction risk for a standard hospital drug protocol

**Action**

* A verified clinician reviews the case and submits an override via the UI

**Result**

* The drug pair is normalized and appended to `guardrails.csv`
* Future queries for this pair return **"CLEARED FOR USE"**, regardless of model score

---

## 📈 Performance

* Designed for **inductive generalization** to unseen drug pairs
* Efficient neighborhood sampling enables scalability to large biomedical graphs
* Optimized for low-latency inference in clinical decision support settings

> Detailed benchmarks and ablation studies are planned for a future release.

---

## ⚖️ License & Legal

### License

This project is licensed under **CC BY-NC 4.0 (Creative Commons Attribution–NonCommercial 4.0 International)**.

* ✅ Academic & research use: allowed with attribution
* ❌ Commercial use: prohibited without a separate license

### Third-Party Notices

* Uses the **OGB-DDI** dataset derived from **DrugBank**
* Underlying data is subject to DrugBank’s **non-commercial license**
* Commercial users must obtain a license directly from DrugBank

### Disclaimer

⚠️ **RESEARCH PROTOTYPE ONLY**

This tool is intended for educational and research purposes. Predictions are mathematical estimates derived from graph topology and **have not been clinically validated**. The authors assume no liability for medical decisions made using this software.