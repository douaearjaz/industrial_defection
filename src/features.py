# src/features.py

import numpy as np
from skimage.feature import hog, local_binary_pattern, graycomatrix, graycoprops


def extract_all_features(gray):
    
    # HOG (shape / contours)
    hog_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8,8),
        cells_per_block=(2,2),
        visualize=False
    )

    #  GLCM (global texture)
    glcm = graycomatrix(
        gray,
        distances=[1],
        angles=[0],
        levels=256,
        symmetric=True,
        normed=True
    )

    glcm_features = [
        graycoprops(glcm, 'contrast')[0,0],
        graycoprops(glcm, 'correlation')[0,0],
        graycoprops(glcm, 'energy')[0,0],
        graycoprops(glcm, 'homogeneity')[0,0]
    ]

    #  LBP (micro-texture)
    P = 8
    R = 1
    lbp = local_binary_pattern(gray, P, R, method="uniform")

    n_bins = P + 2
    lbp_hist, _ = np.histogram(
        lbp.ravel(),
        bins=n_bins,
        range=(0, n_bins),
        density=True
    )

    #  concat all features
    return np.concatenate([hog_features, glcm_features, lbp_hist])