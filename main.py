import cv2 
import numpy as np 
import os
from skimage.morphology import skeletonize
INPUT_DIR = "data/input_binaries/"
OUTPUT_DIR = "data/outputs/"
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)
def process_pore_image(file_name):
    path=os.path.join(INPUT_DIR,file_name)
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"❌ Error: {file_name} nahi mili. Path check karein.")
        return 
    pore_pixels = np.sum(img == 255)
    total_pixels = img.size
    porosity = (pore_pixels / total_pixels) * 100
    binary_bool = (img == 255)
    skeleton = skeletonize(binary_bool)
    skeleton_img = (skeleton * 255).astype(np.uint8)
    cv2.imwrite(os.path.join(OUTPUT_DIR, f"skeleton_{file_name}"), skeleton_img)
    status = "High Flow" if porosity > 20 else "Low Flow"
    print(f"--- Result for {file_name} ---")
    print(f"Porosity: {porosity:.2f}%")
    print(f"Prediction: {status} Potential")
    print(f"✅ Skeleton saved in: {OUTPUT_DIR}\n")
image_files = ["img1.jpg", "img2.jpg", "img3.jpg"]
print("🚀 DeepPore Analysis Shuru Ho Raha Hai...\n")
for img_name in image_files:
    process_pore_image(img_name)