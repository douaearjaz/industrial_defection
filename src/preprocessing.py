import cv2
import numpy as np


def preprocess_image(img, size=(128, 128)):
    """
    Input  : image BGR (cv2)
    Output : image gray preprocessée (uint8, prête pour extract_all_features)

    Étapes :
      1. Resize
      2. Grayscale
      3. Correction de luminosité (CLAHE)
      4. Débruitage (filtre bilatéral)
      5. Normalisation 0-255
    """
    if img is None:
        return None

    # ── 1. Resize ────────────────────────────────────────────────────────────
    img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)

    # ── 2. Grayscale ─────────────────────────────────────────────────────────
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # ── 3. CLAHE — correction du contraste local ──────────────────────────────
    # Indispensable quand l'éclairage de la webcam est inégal ou trop faible.
    # clipLimit : force du rehaussement (2.0 = valeur sûre, monter à 3.0 si image très sombre)
    # tileGridSize : taille des tuiles locales (8x8 standard)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray  = clahe.apply(gray)

    # ── 4. Débruitage bilatéral ───────────────────────────────────────────────
    # Lisse le bruit de capteur SANS flouter les bords/contours.
    # d=9 : diamètre du voisinage | sigmaColor/Space=75 : tolérance couleur & spatiale
    gray = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)

    # ── 5. Normalisation min-max → [0, 255] ───────────────────────────────────
    # Garantit une plage dynamique complète quelle que soit la luminosité de la pièce.
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    return gray


# ─────────────────────────────────────────────────────────────────────────────
# Utilitaire optionnel : version qui retourne AUSSI le masque de seuillage
# (utile pour visualiser ce que le modèle "voit" pendant les tests)
# ─────────────────────────────────────────────────────────────────────────────
def preprocess_with_mask(img, size=(128, 128)):
    """
    Même pipeline que preprocess_image, plus un masque binaire adaptatif.
    Retourne : (gray, mask)
    """
    gray = preprocess_image(img, size)
    if gray is None:
        return None, None

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    mask = cv2.adaptiveThreshold(
        blurred, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=11, C=4
    )
    # Nettoyage morphologique du masque
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    return gray, mask