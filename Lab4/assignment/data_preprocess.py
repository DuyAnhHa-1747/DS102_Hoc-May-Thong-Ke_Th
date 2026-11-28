import os
import numpy as np
import cv2 as cv

BASE_DIR = "chest_xray_dataset"
LABEL = {
    "NORMAL": 1,
    "PNEUMONIA": -1
}


def get_data(split: str = "train", base_dir: str = BASE_DIR):
    images = []
    labels = []
    for folder in os.listdir(os.path.join(base_dir, split)):
        if folder not in LABEL:
            continue
        label = folder
        for img_file in os.listdir(os.path.join(base_dir, split, folder)):
            img = cv.imread(os.path.join(base_dir, split, folder, img_file), cv.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv.resize(img, (128, 128), interpolation=cv.INTER_NEAREST_EXACT)
            images.append(img.flatten() / 255.0)
            labels.append(LABEL[label])

    return np.array(images, dtype=np.float32), np.array(labels, dtype=np.int32)