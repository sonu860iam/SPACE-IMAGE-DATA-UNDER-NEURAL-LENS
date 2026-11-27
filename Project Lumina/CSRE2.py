import os
import numpy as np
from astropy.io import fits
from sklearn.tree import DecisionTreeRegressor

# --- RESEARCH SETTINGS ---
RAW_DIR = "hubble_data/raw/mastDownload/HST"
CAL_DIR = "hubble_data/calibrated/mastDownload/HST"

# --- 1. DATA MATCHING LOGIC ---
def get_fits_dict(directory):
    file_map = {}
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith(".fits"):
                # Unique 9-character identifier 
                rootname = file[:9].lower()
                file_map[rootname] = os.path.join(root, file)
    return file_map

# --- 2. LOADING & FEATURE UTILS ---
def load_fits(path):
    """Extracts raw intensity values from the FITS data structure[cite: 125, 491]."""
    try:
        with fits.open(path) as hdul:
            data = None
            for ext in hdul:
                if ext.data is not None and len(ext.data.shape) == 2:
                    data = ext.data.astype(np.float32)
                    break
            if data is None: return None
            data = np.nan_to_num(data)
            # Normalization for numerical stability across deep exposures
            denom = np.max(data) - np.min(data)
            return (data - np.min(data)) / (denom + 1e-8)
    except Exception as e:
        print(f"Error loading {path}: {e}")
        return None

def get_magnitude(patch, radius):
    """
    Calculates magnitude: $$m = C_{v} - 2.5 \log_{10}(ADU)$$[cite: 94, 494].
    Uses circular aperture summation[cite: 495, 496].
    """
    h, w = patch.shape
    center_y, center_x = h // 2, w // 2
    y, x = np.ogrid[-center_y:h-center_y, -center_x:w-center_x]
    
    mask = x*x + y*y <= radius*radius
    adu_flux = np.sum(patch[mask])
    
    # Zeropoint 23.0 established for these Hubble fields [cite: 115]
    return 23.0 - 2.5 * np.log10(max(adu_flux, 1e-6))

def create_pixel_dataset(raw_img, cal_img):
    X, Y = [], []
    h, w = raw_img.shape
    num_samples = 5000 
    
    # 5x5 patches centered on sampled pixels 
    iy = np.random.randint(2, h-2, num_samples)
    ix = np.random.randint(2, w-2, num_samples)

    for y, x in zip(iy, ix):
        patch_5x5 = raw_img[y-2:y+3, x-2:x+3]
        core_3x3 = patch_5x5[1:4, 1:4].flatten()
        
        # --- FEATURE MAPPING (Appendix A) ---
        # Features 1-9: Raw pixels [cite: 491]
        features = list(core_3x3)
        # Feature 10: Attribute 20 (Standard Deviation) 
        features.append(np.std(core_3x3))
        # Feature 11: Attribute 16 (Mag ratio r=2.0 / r=1.0) 
        m1 = get_magnitude(patch_5x5, radius=1.0)
        m2 = get_magnitude(patch_5x5, radius=2.0)
        features.append(m2 / (m1 + 1e-8))
        # Feature 12: Peak Intensity ratio [cite: 493, 496]
        features.append(np.max(core_3x3) / (np.mean(core_3x3) + 1e-8))
        
        X.append(features)
        Y.append(cal_img[y, x])
    
    return np.array(X), np.array(Y)

# --- 3. EXECUTION & TRAINING ---
print("Scanning directories and building pair index...")
raw_map = get_fits_dict(RAW_DIR)
cal_map = get_fits_dict(CAL_DIR)
pairs = [(r_path, cal_map[k]) for k, r_path in raw_map.items() if k in cal_map]

if not pairs:
    print("No matching pairs found. Check folder structures.")
else:
    print(f"Successfully matched {len(pairs)} pairs.\n")
    X_all, Y_all = [], []

    for raw_path, cal_path in pairs:
        print(f"Processing: {os.path.basename(raw_path)}")
        raw_img = load_fits(raw_path)
        cal_img = load_fits(cal_path)
        
        if raw_img is None or cal_img is None: continue
        min_h, min_w = min(raw_img.shape[0], cal_img.shape[0]), min(raw_img.shape[1], cal_img.shape[1])
        
        X, Y = create_pixel_dataset(raw_img[:min_h, :min_w], cal_img[:min_h, :min_w])
        X_all.append(X)
        Y_all.append(Y)

    X_train = np.vstack(X_all)
    y_train = np.concatenate(Y_all)

    print(f"\nFinal Dataset Shape: {X_train.shape}")
    model = DecisionTreeRegressor(max_depth=10)
    model.fit(X_train, y_train)
    print("Model trained successfully with 12 research features!")