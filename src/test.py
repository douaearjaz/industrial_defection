import cv2
import numpy as np
from features import extract_all_features
from model_utils import load_pipeline
from preprocessing import preprocess_image

# ─── Paramètres ────────────────────────────────────────────────────────────────
SHOW_CONTOURS   = True   # afficher les contours segmentés
SHOW_DEBUG_WIN  = True   # afficher la fenêtre de preprocessing (gris + seuil)
CONF_THRESHOLD  = 0.5    # seuil de probabilité (si le modèle supporte predict_proba)
MIN_CONTOUR_AREA = 500   # ignorer les petits contours (bruit)
# ───────────────────────────────────────────────────────────────────────────────

def draw_contours_on_frame(frame, gray):
    """Segmente l'image preprocessée et dessine les contours sur la frame couleur."""
    # Seuillage adaptatif — robuste aux variations d'éclairage
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh  = cv2.adaptiveThreshold(
        blurred, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=11, C=4
    )

    # Morphologie pour fermer les trous
    kernel  = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Extraction des contours
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Filtrage par aire minimale
    significant = [c for c in contours if cv2.contourArea(c) > MIN_CONTOUR_AREA]

    # Dessin des contours + bounding boxes
    cv2.drawContours(frame, significant, -1, (0, 255, 255), 2)  # contours en jaune
    for c in significant:
        x, y, w, h = cv2.boundingRect(c)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 165, 0), 1)  # bbox en orange

    return frame, thresh, len(significant)


def run_detection():
    model, scaler, pca = load_pipeline()
    has_proba = hasattr(model, "predict_proba")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERREUR] Impossible d'ouvrir la caméra.")
        return

    # Optionnel : forcer une résolution fixe
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("[INFO] Appuyer sur 'q' pour quitter, 's' pour sauvegarder une capture.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERREUR] Lecture de frame échouée.")
            break

        # ── Preprocessing ────────────────────────────────────────────────────
        gray = preprocess_image(frame)      # → image uint8 en niveaux de gris

        # ── Contours ─────────────────────────────────────────────────────────
        n_contours = 0
        thresh_vis = gray
        if SHOW_CONTOURS:
            frame, thresh_vis, n_contours = draw_contours_on_frame(frame, gray)

        # ── Features + prédiction ────────────────────────────────────────────
        features = np.array(extract_all_features(gray)).reshape(1, -1)
        features = scaler.transform(features)
        features = pca.transform(features)

        pred  = model.predict(features)[0]
        label = "DEFAUT" if pred == 1 else "OK"
        color = (0, 0, 255) if pred == 1 else (0, 255, 0)

        # Probabilité (si disponible)
        prob_text = ""
        if has_proba:
            proba     = model.predict_proba(features)[0]
            prob_defect = proba[1] if len(proba) > 1 else proba[0]
            prob_text = f"  ({prob_defect*100:.1f}%)"

        # ── Affichage HUD ────────────────────────────────────────────────────
        # Fond semi-transparent pour le texte
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (400, 90), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)

        cv2.putText(frame, f"Etat : {label}{prob_text}",
                    (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
        cv2.putText(frame, f"Contours detectes : {n_contours}",
                    (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1)

        # ── Fenêtre principale ───────────────────────────────────────────────
        cv2.imshow("Detection Defauts", frame)

        # ── Fenêtre debug (preprocessing) ───────────────────────────────────
        if SHOW_DEBUG_WIN:
            debug = cv2.resize(thresh_vis, (320, 240))
            cv2.imshow("Debug - Seuillage", debug)

        # ── Touches ─────────────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            cv2.imwrite("capture.png", frame)
            print("[INFO] Capture sauvegardée : capture.png")

    cap.release()
    cv2.destroyAllWindows()
    print(f"[FIN] Dernière prédiction : {pred}")


if __name__ == "__main__":
    run_detection()