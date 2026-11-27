from astroquery.mast import Observations

# 
obs = Observations.query_criteria(
    objectname="M31",
    obs_collection="HST",          # ONLY HST (critical)
    dataproduct_type="image"
)

print(f"Observations: {len(obs)}")

 
products = Observations.get_product_list(obs)

print(f"Total products: {len(products)}")

# 
filtered = Observations.filter_products(
    products,
    productType="SCIENCE"
)

# Keep only FITS files
filtered = filtered[
    [str(f).lower().endswith('.fits') for f in filtered['productFilename']]
]

print(f"Filtered FITS science files: {len(filtered)}")

# 
# STEP 4: SEPARATE RAW & CALIBRATED (FROM SAME SOURCE)
# 
raw_table = filtered[filtered['calib_level'] == 1]
cal_table = filtered[filtered['calib_level'] >= 2]

print(f"RAW files: {len(raw_table)}")
print(f"CALIBRATED files: {len(cal_table)}")
# 
# Instead of random slicing, take SAME observation IDs

common_obs_ids = set(raw_table['obs_id']).intersection(set(cal_table['obs_id']))

print(f"Common observations: {len(common_obs_ids)}")

# Filter only common ones
raw_table = raw_table[[obs_id in common_obs_ids for obs_id in raw_table['obs_id']]]
cal_table = cal_table[[obs_id in common_obs_ids for obs_id in cal_table['obs_id']]]

# Limit size (safe download)
raw_table = raw_table[:10]
cal_table = cal_table[:10]

# 
Observations.download_products(raw_table, download_dir="hubble_data/raw")
Observations.download_products(cal_table, download_dir="hubble_data/calibrated")

print("✅ Download complete (PAIRABLE DATA).")