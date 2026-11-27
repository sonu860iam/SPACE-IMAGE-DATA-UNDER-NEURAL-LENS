import os
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from sklearn.tree import DecisionTreeRegressor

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
    # Added 'r' to fix the SyntaxWarning for LaTeX-style strings
    r"""Calculates $m = 23.0 - 2.5 \log_{10}(\text{flux})$."""
    h, w = patch.shape
    center_y, center_x = h // 2, w // 2
    y, x = np.ogrid[-center_y:h-center_y, -center_x:w-center_x]
    mask = x*x + y*y <= radius*radius
    adu_flux = np.sum(patch[mask])
    return 23.0 - 2.5 * np.log10(max(adu_flux, 1e-6))

# --- 2. STATIC DEFECT IDENTIFICATION ---
def get_hot_pixel_mask(pairs, threshold=0.15):
    masks = []
    for r_path, _ in pairs:
        img = load_fits(r_path)
        if img is not None:
            masks.append(img > threshold)
    
    if not masks: return None
    
    min_h = min(m.shape[0] for m in masks)
    min_w = min(m.shape[1] for m in masks)
    masks = [m[:min_h, :min_w] for m in masks]
    
    return np.logical_and.reduce(masks)

def create_purified_dataset(raw_img, cal_img, hot_mask):
    X, Y = [], []
    # Strict shared boundaries
    h = min(raw_img.shape[0], cal_img.shape[0], hot_mask.shape[0])
    w = min(raw_img.shape[1], cal_img.shape[1], hot_mask.shape[1])
    
    num_samples = 5000 
    count = 0
    while count < num_samples:
        y, x = np.random.randint(2, h-2), np.random.randint(2, w-2)
        
        if hot_mask[y, x]:
            continue
            
        patch_5x5 = raw_img[y-2:y+3, x-2:x+3]
        core_3x3 = patch_5x5[1:4, 1:4].flatten()
        
        m1 = get_magnitude(patch_5x5, 1.0)
        m2 = get_magnitude(patch_5x5, 2.0)
        
        # 12 Research Features
        features = list(core_3x3) + [
            np.std(core_3x3), 
            m2 / (m1 + 1e-8), 
            np.max(core_3x3) / (np.mean(core_3x3) + 1e-8)
        ]
        
        X.append(features)
        Y.append(cal_img[y, x])
        count += 1
    
    return np.array(X), np.array(Y)

# --- 4. THE EXECUTION PIPELINE (Order is Critical) ---

# First: Discover the data
print("Scanning directories...")
raw_map = get_fits_dict(RAW_DIR)
cal_map = get_fits_dict(CAL_DIR)
pairs = [(r, cal_map[k]) for k, r in raw_map.items() if k in cal_map]

if not pairs:
    print("Error: No matched pairs found. Check your file paths.")
else:
    # Second: Generate the mask
    print("Step 1: Generating Static Hot Pixel Mask...")
    hot_mask = get_hot_pixel_mask(pairs)

    # Third: Train the model
    print("Step 2: Training Purified Decision Tree...")
    X_all, Y_all = [], []
    for r_p, c_p in pairs:
        print(f"Purifying: {os.path.basename(r_p)}")
        r_img, c_img = load_fits(r_p), load_fits(c_p)
        if r_img is None or c_img is None: continue
        
        # Alignment is handled inside the function
        X, Y = create_purified_dataset(r_img, c_img, hot_mask)
        X_all.append(X)
        Y_all.append(Y)

    model = DecisionTreeRegressor(max_depth=12)
    model.fit(np.vstack(X_all), np.concatenate(Y_all))
    print("Model trained successfully.")

    # Fourth: Visualization
    print("Step 3: Applying Combined Filtration & Visualizing...")
    test_r = load_fits(pairs[0][0])
    test_c = load_fits(pairs[0][1])
    crop = 300
    denoised = np.zeros((crop, crop))

    for i in range(2, crop-2):
        for j in range(2, crop-2):
            if hot_mask[i, j]:
                denoised[i, j] = test_c[i, j] 
                continue
            
            p5x5 = test_r[i-2:i+3, j-2:j+3]
            c3x3 = p5x5[1:4, 1:4].flatten()
            m1, m2 = get_magnitude(p5x5, 1.0), get_magnitude(p5x5, 2.0)
            feat = list(c3x3) + [np.std(c3x3), m2/(m1+1e-8), np.max(c3x3)/(np.mean(c3x3)+1e-8)]
            denoised[i, j] = model.predict([feat])[0]

    # Display Results
    plt.figure(figsize=(15, 5))
    plt.subplot(131); plt.imshow(test_r[:crop, :crop], cmap='gray'); plt.title("Input (Noisy)")
    plt.subplot(132); plt.imshow(denoised, cmap='gray'); plt.title("Combined Denoising\n(DT + Mask)")
    plt.subplot(133); plt.imshow(np.abs(denoised - test_c[:crop, :crop]), cmap='hot'); plt.title("Residual Map")
    plt.show()