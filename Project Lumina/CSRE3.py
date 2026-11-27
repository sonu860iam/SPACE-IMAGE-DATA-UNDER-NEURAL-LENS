import os
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from sklearn.tree import DecisionTreeRegressor

# --- SETTINGS ---
RAW_DIR = "hubble_data/raw/mastDownload/HST"
CAL_DIR = "hubble_data/calibrated/mastDownload/HST"

# --- 1. DATA MATCHING ---
def get_fits_dict(directory):
    file_map = {}
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith(".fits"):
                rootname = file[:9].lower()
                file_map[rootname] = os.path.join(root, file)
    return file_map

raw_map = get_fits_dict(RAW_DIR)
cal_map = get_fits_dict(CAL_DIR)
pairs = [(r_path, cal_map[k]) for k, r_path in raw_map.items() if k in cal_map]

# --- 2. LOADING & FEATURE UTILS ---
def load_fits(path):
    with fits.open(path) as hdul:
        data = None
        for ext in hdul:
            if ext.data is not None and len(ext.data.shape) == 2:
                data = ext.data.astype(np.float32)
                break
        if data is None: return None
        data = np.nan_to_num(data)
        return (data - np.min(data)) / (np.max(data) - np.min(data) + 1e-8)

def create_pixel_dataset(raw_img, cal_img):
    X, Y = [], []
    h, w = raw_img.shape
    num_samples = 5000 
    iy = np.random.randint(1, h-1, num_samples)
    ix = np.random.randint(1, w-1, num_samples)
    for y, x in zip(iy, ix):
        patch = raw_img[y-1:y+2, x-1:x+2].flatten()
        # Adding Attribute 20 (Std Dev) as suggested by research 
        features = list(patch) + [np.std(patch), np.max(patch)/(np.mean(patch)+1e-8)]
        X.append(features)
        Y.append(cal_img[y, x])
    return np.array(X), np.array(Y)

# --- 3. TRAIN THE MODEL ---
X_all, Y_all = [], []
for r, c in pairs:
    r_img, c_img = load_fits(r), load_fits(c)
    if r_img is None or c_img is None: continue
    min_h, min_w = min(r_img.shape[0], c_img.shape[0]), min(r_img.shape[1], c_img.shape[1])
    X, Y = create_pixel_dataset(r_img[:min_h, :min_w], c_img[:min_h, :min_w])
    X_all.append(X); Y_all.append(Y)

model = DecisionTreeRegressor(max_depth=10)
model.fit(np.vstack(X_all), np.concatenate(Y_all))
print("Model trained. Starting Denoising...")

# --- 4. FAST DENOISING & VISUALIZATION ---
test_raw = load_fits(pairs[0][0])
test_cal = load_fits(pairs[0][1])
h, w = test_raw.shape
denoised = np.zeros((h, w))
# --- 4. SEQUENTIAL DENOISING & VISUALIZATION FOR ALL SAMPLES ---
for idx, (r_path, c_path) in enumerate(pairs):
    print(f"Denoising sample {idx+1}/{len(pairs)}: {os.path.basename(r_path)}")
    
    test_raw = load_fits(r_path)
    test_cal = load_fits(c_path)
    
    if test_raw is None or test_cal is None:
        continue
        
    h, w = test_raw.shape
    denoised = np.zeros((h, w))

    # Using a 200x200 crop for speed in research testing
    crop = 200
    for i in range(1, crop):
        for j in range(1, crop):
            patch = test_raw[i-1:i+2, j-1:j+2].flatten()
            # 11-feature vector: 9 pixels + Std Dev + Peak/Mean Ratio
            feat = list(patch) + [np.std(patch), np.max(patch)/(np.mean(patch)+1e-8)]
            denoised[i, j] = model.predict([feat])[0]

    # Display results for current sample
    plt.figure(figsize=(15, 5))
    plt.subplot(131); plt.imshow(test_raw[:crop, :crop], cmap='gray'); plt.title(f"Sample {idx+1}: Noisy RAW")
    plt.subplot(132); plt.imshow(denoised[:crop, :crop], cmap='gray'); plt.title(f"Sample {idx+1}: Denoised")
    plt.subplot(133); plt.imshow(test_cal[:crop, :crop], cmap='gray'); plt.title(f"Sample {idx+1}: Ground Truth")
    
    plt.show() # Close this window to see the next sample

# Processing a small 200x200 patch first so you don't have to wait an hour!
crop = 200
for i in range(1, crop):
    for j in range(1, crop):
        patch = test_raw[i-1:i+2, j-1:j+2].flatten()
        feat = list(patch) + [np.std(patch), np.max(patch)/(np.mean(patch)+1e-8)]
        denoised[i, j] = model.predict([feat])[0]

# Display results
plt.figure(figsize=(12, 4))
plt.subplot(131); plt.imshow(test_raw[:crop, :crop], cmap='gray'); plt.title("Noisy RAW")
plt.subplot(132); plt.imshow(denoised[:crop, :crop], cmap='gray'); plt.title("Denoised")
plt.subplot(133); plt.imshow(test_cal[:crop, :crop], cmap='gray'); plt.title("Ground Truth")
plt.show()