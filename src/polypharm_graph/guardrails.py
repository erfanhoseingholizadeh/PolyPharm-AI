import pandas as pd
import os
import datetime
from pathlib import Path

CURRENT_FILE = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_FILE.parent.parent.parent
CSV_PATH = PROJECT_ROOT / "data" / "safe_combinations.csv"

print(f"[DEBUG] Guardrails using database at: {CSV_PATH}")

class SafetyGuard:
    def __init__(self):
        self.safe_pairs = {}
        self.load_rules()

    def load_rules(self):
        """Loads safe combinations from CSV into memory."""
        # 1. Ensure Directory Exists
        CSV_PATH.parent.mkdir(parents=True, exist_ok=True)

        # 2. Create File if Missing
        if not CSV_PATH.exists():
            print(f"[INIT] Creating new guardrails DB at {CSV_PATH}")
            with open(CSV_PATH, 'w') as f:
                f.write("drug_a_id,drug_b_id,reason\n")
            return

        # 3. Load Data
        try:
            # Check if file is empty
            if CSV_PATH.stat().st_size == 0:
                with open(CSV_PATH, 'w') as f:
                    f.write("drug_a_id,drug_b_id,reason\n")
                return

            df = pd.read_csv(CSV_PATH)
            count = 0
            for _, row in df.iterrows():
                try:
                    # Parse IDs safely
                    id_a = int(row['drug_a_id'])
                    id_b = int(row['drug_b_id'])
                    pair = frozenset({id_a, id_b})
                    self.safe_pairs[pair] = row['reason']
                    count += 1
                except (ValueError, KeyError):
                    continue 
            print(f"[INFO] Loaded {count} safe combinations from disk.")
        except Exception as e:
            print(f"[ERROR] Failed to load guardrails: {e}")

    def check(self, drug_a_idx, drug_b_idx):
        pair = frozenset({drug_a_idx, drug_b_idx})
        if pair in self.safe_pairs:
            return True, self.safe_pairs[pair]
        return False, None

    def add_rule(self, drug_a_idx, drug_b_idx, reason="Clinician Override"):
        # 1. Update Memory
        pair = frozenset({drug_a_idx, drug_b_idx})
        self.safe_pairs[pair] = reason
        
        # 2. Create Timestamp
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # 3. Update File (Append Mode)
        try:
            print(f"[ACTION] Writing rule for {drug_a_idx} + {drug_b_idx} to disk...")
            with open(CSV_PATH, "a") as f:
                # Appending the timestamp to the reason makes it visible in the CSV
                f.write(f"{drug_a_idx},{drug_b_idx},{reason} (Logged: {timestamp})\n")
                f.flush()     # Force write to disk immediately
                os.fsync(f.fileno()) # Double ensure OS writes it
            print("[SUCCESS] Rule saved.")
            return True
        except Exception as e:
            print(f"[CRITICAL ERROR] Could not write to CSV: {e}")
            return False

# Singleton Instance
guard = SafetyGuard()

# Public Wrappers
def check_guardrails(drug_a_idx, drug_b_idx):
    return guard.check(drug_a_idx, drug_b_idx)

def add_safe_pair(drug_a_idx, drug_b_idx, reason):
    return guard.add_rule(drug_a_idx, drug_b_idx, reason)