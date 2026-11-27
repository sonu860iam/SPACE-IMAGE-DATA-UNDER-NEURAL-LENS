import os

raw_dir = "hubble_data/raw/mastDownload/HST"
cal_dir = "hubble_data/calibrated/mastDownload/HST"

def get_fits_dict(directory):
    file_map = {}
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith(".fits"):
                # Extract first 9 chars (e.g., 'iaab21rdq')
                rootname = file[:9].lower()
                file_map[rootname] = os.path.join(root, file)
    return file_map

print("Scanning directories...")
raw_map = get_fits_dict(raw_dir)
cal_map = get_fits_dict(cal_dir)

pairs = []
for rootname, r_path in raw_map.items():
    if rootname in cal_map:
        pairs.append((r_path, cal_map[rootname]))

print(f"Found {len(raw_map)} RAW datasets.")
print(f"Found {len(cal_map)} CALIBRATED datasets.")
print(f"\nSuccessfully matched pairs: {len(pairs)}")

if pairs:
    print("\nSample Pair Found:")
    print(f"RAW: {os.path.basename(pairs[0][0])}")
    print(f"CAL: {os.path.basename(pairs[0][1])}")