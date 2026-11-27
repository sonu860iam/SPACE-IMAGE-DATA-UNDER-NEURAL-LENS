import os
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.visualization import ZScaleInterval
from sklearn.tree import DecisionTreeRegressor

# --- 1. DATA MATCHING & LOADING ---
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

def load_fits(path):
    with fits.open(path) as hdul:
        data = None
        for ext in hdul:
            if ext.data is not None and len(ext.data.shape) == 2:
                data = ext.data.astype(np.float32)
                break
        if data is None: return None
        data = np.nan_to_num(data)
        denom = np.max(data) - np.min(data)
        return (data - np.min(data)) / (denom + 1e-8)

def get_magnitude(patch, radius):
    h, w = patch.shape
    center_y, center_x = h // 2, w // 2
    y, x = np.ogrid[-center_y:h-center_y, -center_x:w-center_x]
    mask = x*x + y*y <= radius*radius
    adu_flux = np.sum(patch[mask])
    return 23.0 - 2.5 * np.log10(max(adu_flux, 1e-6))

def create_pixel_dataset(raw_img, cal_img):
    X, Y = [], []
    h, w = raw_img.shape
    num_samples = 5000 
    iy = np.random.randint(2, h-2, num_samples)
    ix = np.random.randint(2, w-2, num_samples)
    for y, x in zip(iy, ix):
        p5x5 = raw_img[y-2:y+3, x-2:x+3]
        c3x3 = p5x5[1:4, 1:4].flatten()
        # 12 Research Features
        m1, m2 = get_magnitude(p5x5, 1.0), get_magnitude(p5x5, 2.0)
        features = list(c3x3) + [np.std(c3x3), m2/(m1+1e-8), np.max(c3x3)/(np.mean(c3x3)+1e-8)]
        X.append(features); Y.append(cal_img[y, x])
    return np.array(X), np.array(Y)

# --- 2. TRAINING & IMPORTANCE ---
raw_map, cal_map = get_fits_dict(RAW_DIR), get_fits_dict(CAL_DIR)
pairs = [(r, cal_map[k]) for k, r in raw_map.items() if k in cal_map]

X_all, Y_all = [], []
for r_p, c_p in pairs:
    r_img, c_img = load_fits(r_p), load_fits(c_p)
    if r_img is None or c_img is None: continue
    h, w = min(r_img.shape[0], c_img.shape[0]), min(r_img.shape[1], c_img.shape[1])
    X, Y = create_pixel_dataset(r_img[:h, :w], c_img[:h, :w])
    X_all.append(X); Y_all.append(Y)

model = DecisionTreeRegressor(max_depth=12) 
model.fit(np.vstack(X_all), np.concatenate(Y_all))

# Plot Feature Importance
f_names = [f"Px{i}" for i in range(9)] + ["Attr 20 (StdDev)", "Attr 16 (RadRatio)", "Peak/Mean"]
importances = model.feature_importances_
idx = np.argsort(importances)
plt.figure(figsize=(10, 5))
plt.barh(range(len(idx)), importances[idx], align='center', color='teal')
plt.yticks(range(len(idx)), [f_names[i] for i in idx]); plt.title("Feature Importance Analysis"); plt.show()

# --- 3. RESIDUAL (ERROR) MAPPING ---
test_r = load_fits(pairs[0][0])
test_c = load_fits(pairs[0][1])
crop = 300
denoised = np.zeros((crop, crop))
for i in range(2, crop-2):
    for j in range(2, crop-2):
        p5x5 = test_r[i-2:i+3, j-2:j+3]
        c3x3 = p5x5[1:4, 1:4].flatten()
        m1, m2 = get_magnitude(p5x5, 1.0), get_magnitude(p5x5, 2.0)
        feat = list(c3x3) + [np.std(c3x3), m2/(m1+1e-8), np.max(c3x3)/(np.mean(c3x3)+1e-8)]
        denoised[i, j] = model.predict([feat])[0]

error_map = np.abs(denoised - test_c[:crop, :crop])
plt.figure(figsize=(15, 5))
plt.subplot(131); plt.imshow(test_r[:crop, :crop], cmap='gray'); plt.title("Input (RAW)")
plt.subplot(132); plt.imshow(denoised, cmap='gray'); plt.title("Predicted (Denoised)")
plt.subplot(133); plt.imshow(error_map, cmap='hot'); plt.title("Residual (Intrusions Found)")
plt.show()