import streamlit as st
import pandas as pd
import torch
import sys
import os
import time
from pathlib import Path

# -----------------------------------------------------------------------------
# 1. Path & Environment Setup
# -----------------------------------------------------------------------------
CURRENT_FILE = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_FILE.parent.parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

# Import backend logic
try:
    from src.polypharm_graph.model import GraphSAGE
    from src.polypharm_graph.dataset import load_data
    from src.polypharm_graph.mapping import load_mapping
    from src.polypharm_graph.guardrails import check_guardrails, add_safe_pair
except ImportError as e:
    st.error(f"❌ Critical Import Error: {e}")
    st.info(f"Debug: Project Root detected as: {PROJECT_ROOT}")
    st.stop()

# -----------------------------------------------------------------------------
# 2. Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="PolyPharm AI",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# -----------------------------------------------------------------------------
# 3. CSS Styling
# -----------------------------------------------------------------------------
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    [data-testid="stSidebar"] { display: none; }
    #MainMenu { visibility: hidden; }
    
    .block-container {
        max-width: 800px;
        padding-top: 5vh;
        padding-bottom: 5rem;
        margin: auto;
    }

    /* Result Cards */
    .result-card-safe {
        background-color: #ecfdf5;
        border-left: 5px solid #10b981;
        padding: 1.5rem;
        border-radius: 8px;
        margin-bottom: 1rem;
    }
    .result-card-danger {
        background-color: #fef2f2;
        border-left: 5px solid #ef4444;
        padding: 1.5rem;
        border-radius: 8px;
        margin-bottom: 1rem;
    }

    /* Footer */
    .footer {
        position: fixed; left: 0; bottom: 0; width: 100%;
        background-color: #f8f9fa; color: #31333F;
        border-top: 1px solid #e0e0e0; z-index: 1000;
        display: flex; justify-content: center; align-items: center;
        gap: 40px; padding: 12px 0; font-size: 14px;
    }
    .status-dot {
        height: 10px; width: 10px; background-color: #28a745;
        border-radius: 50%; display: inline-block; margin-right: 8px;
    }
    </style>
    """, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 4. Resource Loading
# -----------------------------------------------------------------------------
@st.cache_resource
def load_resources():
    """Loads model and mappings. Caches results to prevent reload on interaction."""
    device = torch.device('cpu') 
    
    # 1. Load Graph Data
    try:
        data, _ = load_data(device)
    except Exception as e:
        return None, f"Failed to load graph data: {e}", None, None

    # 2. Initialize Model
    model = GraphSAGE(data.num_nodes, hidden_channels=256)
    
    # Absolute path to model file
    model_path = PROJECT_ROOT / "model_final.pt"
    
    if not model_path.exists():
        return None, f"Model file missing at: {model_path}", None, None
        
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
    except Exception as e:
        return None, f"Model architecture mismatch: {e}", None, None

    # 3. Load Mappings
    try:
        node_to_db = load_mapping()
        
        name_path = PROJECT_ROOT / "data" / "drug_names.csv"
        if name_path.exists():
            df_names = pd.read_csv(name_path)
            db_to_name = dict(zip(df_names['drug_id'], df_names['name']))
        else:
            db_to_name = {}

        search_list = []
        name_to_node_idx = {}
        
        for node_idx in range(data.num_nodes):
            db_id = node_to_db.get(node_idx, "Unknown")
            real_name = db_to_name.get(db_id, db_id) 
            # Clean display name
            display_name = f"{real_name} ({db_id})"
            search_list.append(display_name)
            name_to_node_idx[display_name] = node_idx
            
    except Exception as e:
        return None, f"Mapping error: {e}", None, None

    return model, data, search_list, name_to_node_idx

# Execution of Loader
model_obj, graph_data, drug_list, drug_map = load_resources()

# Error handling block
if isinstance(model_obj, type(None)): 
    # If the first return is None, the second is the error message
    st.error(f"🛑 System Initialization Failed: {graph_data}")
    st.stop()

# -----------------------------------------------------------------------------
# 5. Main Interface
# -----------------------------------------------------------------------------

st.markdown("<h1 style='text-align: center; margin-bottom: 0;'>PolyPharm Interaction Checker</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: gray; margin-bottom: 30px;'>Predictive Toxicology Engine powered by Deep Graph Learning</p>", unsafe_allow_html=True)

# Callback to clear results if inputs change
def reset_analysis():
    st.session_state['analyze_clicked'] = False

with st.container():
    c1, c2 = st.columns(2)
    with c1:
        drug_a_name = st.selectbox("Primary Agent", options=drug_list, index=0, on_change=reset_analysis)
    with c2:
        drug_b_name = st.selectbox("Secondary Agent", options=drug_list, index=1, on_change=reset_analysis)
    
    st.write("")
    analyze_btn = st.button("RUN ANALYSIS", type="primary", use_container_width=True)

    if analyze_btn:
        st.session_state['analyze_clicked'] = True

# -----------------------------------------------------------------------------
# 6. Analysis Logic
# -----------------------------------------------------------------------------
if st.session_state.get('analyze_clicked', False):
    
    idx_a = drug_map[drug_a_name]
    idx_b = drug_map[drug_b_name]
    
    if idx_a == idx_b:
        st.warning("⚠️ Please select two different drugs.")
    else:
        with st.spinner("Analyzing molecular pathways..."):
            time.sleep(0.4) 
            
            # Inference
            with torch.no_grad():
                z = model_obj.encode(torch.arange(graph_data.num_nodes), graph_data.edge_index)
                score = (z[idx_a] * z[idx_b]).sum()
                prob = torch.sigmoid(score).item()
            
            # Guardrails
            is_safe_override, override_reason = check_guardrails(idx_a, idx_b)

        st.divider()

        # --- RESULTS VIEW ---
        if is_safe_override:
            st.markdown(f"""
            <div class="result-card-safe">
                <h3 style="color:#065f46; margin:0;">✅ CLEARED FOR USE</h3>
                <p style="color:#047857; margin:0;"><strong>Protocol Override:</strong> {override_reason}</p>
            </div>
            """, unsafe_allow_html=True)
            st.caption(f"Underlying Model Score: {prob:.1%}")
        
        else:
            # === RISK VIEW ===
            if prob > 0.70:
                st.markdown(f"""
                <div class="result-card-danger">
                    <h3 style="color:#991b1b; margin:0;">⚠️ INTERACTION DETECTED</h3>
                    <p style="color:#b91c1c; margin:0;">Significant probability of adverse synergistic effects.</p>
                </div>
                """, unsafe_allow_html=True)
                metric_color = "inverse"
            else:
                st.info("ℹ️ No critical interactions found. Monitor standard vitals.")
                metric_color = "normal"

            col1, col2 = st.columns([1, 2])
            with col1:
                st.metric("Interaction Probability", f"{prob:.1%}", delta="Risk Level", delta_color=metric_color)
            
            with col2:
                st.write("**Confidence Gauge**")
                st.progress(prob)

            # Feedback Form
            if prob > 0.60:
                st.write("")
                with st.expander("👨‍⚕️ Clinical Feedback & Override"):
                    with st.form("feedback_form"):
                        reason_input = st.text_input("Clinical Justification", placeholder="e.g. Standard Sinus Protocol")
                        submitted = st.form_submit_button("✅ Verify Safe")
                        
                        if submitted:
                            if reason_input:
                                success = add_safe_pair(idx_a, idx_b, reason_input)
                                if success:
                                    st.toast("Protocol Updated!", icon="💾")
                                    time.sleep(1)
                                    st.rerun()
                                else:
                                    st.error("Database Error.")
                            else:
                                st.warning("Justification required.")

# -----------------------------------------------------------------------------
# 7. Footer
# -----------------------------------------------------------------------------
st.markdown("""
<div style='text-align: center; color: #9ca3af; font-size: 12px; margin-top: 40px; margin-bottom: 100px;'>
    <p><strong>⚠️ RESEARCH PROTOTYPE ONLY</strong></p>
    <p>License: CC BY-NC 4.0</p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="footer">
    <div class="status-item"><span class="status-dot"></span> Model Online</div>
    <div class="status-item"><span class="status-dot"></span> Guardrail Protocol: Active</div>
    <div class="status-item">v1.0.2</div>
</div>
""", unsafe_allow_html=True)