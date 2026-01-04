import pandas as pd
import requests
import os
import time
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from .mapping import load_mapping

def fetch_name_from_pubchem(drug_id):
    """
    Queries PubChem PUG REST API to resolve a DrugBank ID (e.g., DB13380) to a Title.
    """
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{drug_id}/property/Title/JSON"
    
    try:
        headers = {'User-Agent': 'PolyPharmGraph/1.0 (contact@example.com)'}
        # Timeout helps prevent hanging on bad connections
        response = requests.get(url, headers=headers, timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            try:
                title = data['PropertyTable']['Properties'][0]['Title']
                return drug_id, title
            except (KeyError, IndexError):
                return drug_id, None
                
        elif response.status_code == 503:
            time.sleep(1) 
            return drug_id, None
            
        else:
            return drug_id, None # Not found (404, etc)
            
    except Exception as e:
        # Catch network errors, timeouts, etc.
        return drug_id, None

def build_full_vocabulary():
    print("[INIT] Starting Comprehensive Drug Name Resolution...")
    
    # 1. Get the list of IDs
    node_map = load_mapping()
    all_db_ids = list(set(node_map.values()))
    
    print(f"[INFO] Found {len(all_db_ids)} unique DrugBank IDs.")
    print("[INFO] Querying PubChem API (This may take 2-3 minutes)...")

    results = {}
    failed = []

    # 2. Parallel Processing with reduced workers to be safer
    with ThreadPoolExecutor(max_workers=4) as executor:
        future_to_id = {executor.submit(fetch_name_from_pubchem, db_id): db_id for db_id in all_db_ids}
        
        for future in tqdm(as_completed(future_to_id), total=len(all_db_ids), unit="drug"):
            try:
                db_id, name = future.result()
                
                if name:
                    results[db_id] = name
                else:
                    results[db_id] = db_id 
                    failed.append(db_id)
            except Exception as e:
                # if a thread completely explodes, we don't kill the main script
                pass

    # 3. Save to Disk
    save_path = Path("data/drug_names.csv")
    df = pd.DataFrame(list(results.items()), columns=['drug_id', 'name'])
    df.to_csv(save_path, index=False)
    
    print("\n" + "="*40)
    print(f"[SUCCESS] Dictionary Built!")
    print(f" - Resolved: {len(results) - len(failed)}")
    print(f" - Fallbacks: {len(failed)} (Kept as ID)")
    print(f" - Saved to: {save_path}")
    print("="*40 + "\n")

if __name__ == "__main__":
    build_full_vocabulary()