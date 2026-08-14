import hashlib
import os

PROJECT_ROOT = os.path.expanduser("~/Projects/msc-fault-detection-ur5")
DATA_DIR = os.path.join(PROJECT_ROOT, "02_data/combined/") 

files_to_check = [f for f in os.listdir(DATA_DIR) if 'fault_payload' in f and f.endswith('.h5')]

print("File Hash Check for Payload Fault Conditions:")
for f in files_to_check[:3]: # Check first 3
    filepath = os.path.join(DATA_DIR, f)
    with open(filepath, 'rb') as file:
        file_hash = hashlib.md5(file.read(4096)).hexdigest()
        print(f"   {f}: {file_hash}")
