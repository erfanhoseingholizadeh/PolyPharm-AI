import pandas as pd
import os
from pathlib import Path

def load_mapping(root_dir="data"):
    """
    Locates and loads the OGB-DDI node-to-drugid mapping file.
    Returns a dictionary: {node_idx: 'DB00123'}
    """
    # 1. Locate the file
    mapping_path = Path(root_dir) / "ogbl_ddi" / "mapping" / "nodeidx2drugid.csv.gz"
    
    if not mapping_path.exists():
        print(f"[WARN] Mapping file not found at {mapping_path}")
        return {}

    print(f"[INIT] Loading Drug Name Mapping from {mapping_path}...")
    try:
        # 2. Load CSV
        df = pd.read_csv(mapping_path)
        
        # 3. Column Selection
        # We try standard names, but if they fail, we grab columns by index [0, 1]
        keys = None
        values = None
        
        # Option A: Check for standard names
        if 'entidx' in df.columns and 'drugid' in df.columns:
            keys = df['entidx']
            values = df['drugid']
        elif 'ent idx' in df.columns and 'drug id' in df.columns:
            keys = df['ent idx']
            values = df['drug id']
        else:
            # Option B: Fallback to positions (Column 0 is ID, Column 1 is Name)
            print(f"[INFO] Column names {list(df.columns)} not recognized. Using index 0 and 1.")
            keys = df.iloc[:, 0]
            values = df.iloc[:, 1]
            
        # 4. Create Dictionary
        mapping = dict(zip(keys, values))
        print(f"[SUCCESS] Loaded {len(mapping)} drug names.")
        return mapping

    except Exception as e:
        print(f"[ERROR] Failed to load mapping: {e}")
        return {}