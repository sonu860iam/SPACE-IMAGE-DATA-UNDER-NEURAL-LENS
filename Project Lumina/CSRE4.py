import os
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.visualization import ZScaleInterval

# --- RESEARCH DIRECTORIES ---
RAW_DIR = "hubble_data/raw/mastDownload/HST"
CAL_DIR = "hubble_data/calibrated/mastDownload/HST"

def get_fits_dict(directory):
    file_map = {}
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith(".fits"):
                rootname = file[:9].lower()
                file_map[rootname] = os.path.join(root, file)
    return file_map

def load_fits_data(path):
    """Loads the primary science array from a FITS file."""
    with fits.open(path) as hdul:
        for ext in hdul:
            if ext.data is not None and len(ext.data.shape) == 2:
                return ext.data.astype('float32')
    return None

# --- EXECUTION ---
raw_map = get_fits_dict(RAW_DIR)
cal_map = get_fits_dict(CAL_DIR)
pairs = [(r_path, cal_map[k]) for k, r_path in raw_map.items() if k in cal_map]

if not pairs:
    print("No matched pairs found. Please verify your folder structure.")
else:
    print(f"Found {len(pairs)} pairs. Generating gallery...")
    zscale = ZScaleInterval()

    for r_path, c_path in pairs:
        raw_data = load_fits_data(r_path)
        cal_data = load_fits_data(c_path)
        
        if raw_data is None or cal_data is None:
            continue
            
        rootname = os.path.basename(r_path)[:9]
        
        # Create the side-by-side comparison
        fig, axes = plt.subplots(1, 2, figsize=(16, 8))
        
        # Display RAW
        vmin_r, vmax_r = zscale.get_limits(raw_data)
        axes[0].imshow(raw_data, cmap='gray', origin='lower', vmin=vmin_r, vmax=vmax_r)
        axes[0].set_title(f"RAW (Input): {rootname}", fontsize=14)
        
        # Display CALIBRATED
        vmin_c, vmax_c = zscale.get_limits(cal_data)
        axes[1].imshow(cal_data, cmap='gray', origin='lower', vmin=vmin_c, vmax=vmax_c)
        axes[1].set_title(f"CALIBRATED (Ground Truth): {rootname}", fontsize=14)
        
        plt.tight_layout()
        plt.show()