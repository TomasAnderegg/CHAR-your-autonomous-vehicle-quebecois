"""Download Milestone 3 real-world data to /home/garate/CHAR/data/"""
import os
import gdown
import zipfile

DATA_DIR = "/home/garate/CHAR/data"
os.makedirs(DATA_DIR, exist_ok=True)

downloads = [
    {
        "url":    "https://drive.google.com/uc?id=17DREGym_-v23f_qbkMHr7vJstbuTt0if",
        "zip":    os.path.join(DATA_DIR, "dlav_val_real.zip"),
        "target": os.path.join(DATA_DIR, "val_real"),
    },
    {
        "url":    "https://drive.google.com/uc?id=1_l6cui0pCJ_caixN0uTkkUOfu6ICO8u5",
        "zip":    os.path.join(DATA_DIR, "test_public_real.zip"),
        "target": os.path.join(DATA_DIR, "test_public_real"),
    },
]

for d in downloads:
    if os.path.exists(d["target"]):
        print(f"Already exists: {d['target']} — skipping")
        continue

    print(f"\nDownloading to {d['zip']} ...")
    gdown.download(d["url"], d["zip"], quiet=False)

    print(f"Extracting to {DATA_DIR} ...")
    with zipfile.ZipFile(d["zip"], 'r') as zf:
        zf.extractall(DATA_DIR)
    print(f"Done: {d['target']}")

print("\nAll downloads complete.")
print(f"val_real:         {DATA_DIR}/val_real")
print(f"test_public_real: {DATA_DIR}/test_public_real")
