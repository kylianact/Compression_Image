import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog
from scipy.fftpack import dct, idct
import collections

# ==========================================
# 1. CONFIGURATION
# ==========================================

VISU_W, VISU_H = 320, 240
GOP_SIZE = 30  
FORCE = 3  
HISTORY_LEN = 150 # Nombre de frames qu'on peut remonter

Q_BASE = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99]
])
Q_MATRIX = Q_BASE * FORCE

# ==========================================
# 2. LOGIQUE MPEG (DCT/Quantization)
# ==========================================

def dct2(block):
    return dct(dct(block.T, norm='ortho').T, norm='ortho')

def idct2(block):
    return idct(idct(block.T, norm='ortho').T, norm='ortho')

def process_image_color(img):
    h, w, c = img.shape
    reconstructed_img = np.zeros_like(img, dtype=float)
    total_zeros = 0
    
    for i in range(0, h, 8):
        for j in range(0, w, 8):
            for k in range(3):
                block = img[i:i+8, j:j+8, k]
                
                # Compression
                freq = dct2(block - 128)
                quant = np.round(freq / Q_MATRIX)
                
                # Stats
                total_zeros += (64 - np.count_nonzero(quant))
                
                # Décompression
                rec_freq = quant * Q_MATRIX
                reconstructed_img[i:i+8, j:j+8, k] = idct2(rec_freq) + 128
                
    return reconstructed_img, total_zeros, (h*w*c)

# ==========================================
# 3. GESTION DE L'INTERACTION (Nouveau)
# ==========================================

# Variables globales pour l'interaction souris
state = {
    "paused": False,
    "history": collections.deque(maxlen=HISTORY_LEN), # Stocke (Type, Img1, Img2, Img3)
    "selected_idx": -1, # -1 = Mode Live, sinon index dans l'historique
    "width_timeline": 0,
    "block_w": 6 # Largeur d'un bloc en pixels
}

def on_mouse_click(event, x, y, flags, param):
    """Gère le clic sur la timeline"""
    if event == cv2.EVENT_LBUTTONDOWN:
        # Vérifier si on clique dans la zone timeline (en bas)
        video_h = VISU_H
        if y > video_h:
            # Calcul de l'index cliqué
            idx = x // state["block_w"]
            
            # Vérifier si l'index est valide dans l'historique actuel
            if 0 <= idx < len(state["history"]):
                state["paused"] = True # On met pause auto pour regarder
                state["selected_idx"] = idx

# ==========================================
# 4. RENDU GRAPHIQUE
# ==========================================

def draw_interface(current_display_imgs, history, selected_idx):
    """Dessine l'image composite finale"""
    img_orig, img_resid, img_result = current_display_imgs
    
    # 1. Partie Vidéo (Haut)
    top_row = np.hstack([img_orig, img_resid, img_result])
    h_top, w_top, _ = top_row.shape
    state["width_timeline"] = w_top # Mettre à jour pour le clic
    
    # 2. Partie Timeline (Bas)
    timeline_h = 80
    canvas = np.zeros((timeline_h, w_top, 3), dtype=np.uint8)
    
    # Dessin des blocs
    bw = state["block_w"]
    
    for i, item in enumerate(history):
        ftype = item[0] # 'I' ou 'P'
        
        # Couleurs
        if ftype == 'I': color = (0, 0, 255) # Rouge
        else:            color = (255, 100, 0) # Bleu
        
        # Si c'est le bloc sélectionné, on le met en Blanc ou Jaune
        if i == selected_idx:
            color = (0, 255, 255) # Jaune flash
            # On dessine un triangle indicateur au dessus
            cv2.arrowedLine(canvas, (i*bw + bw//2, 10), (i*bw + bw//2, 25), (0,255,255), 2)

        # Rectangle du bloc
        cv2.rectangle(canvas, (i*bw, 30), (i*bw + bw - 1, timeline_h - 10), color, -1)
        
        # Texte I/P tous les quelques blocs pour ne pas surcharger
        if bw > 10 or (bw <= 10 and i % 5 == 0) or ftype == 'I':
            cv2.putText(canvas, ftype, (i*bw + 1, timeline_h - 15), cv2.FONT_HERSHEY_PLAIN, 0.8, (255, 255, 255), 1)

    # Infos Texte
    status = "PAUSE (Cliquez pour naviguer)" if state["paused"] else "LECTURE (Espace pour pause)"
    cv2.putText(canvas, f"[ESPACE] {status}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    
    if selected_idx != -1:
        ftype = history[selected_idx][0]
        desc = "IMAGE COMPLETE (Keyframe)" if ftype == 'I' else "DIFFERENCE (Delta)"
        cv2.putText(canvas, f"Inspection Frame {selected_idx}: {ftype} - {desc}", (300, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    return np.vstack([top_row, canvas])

# ==========================================
# 5. BOUCLE PRINCIPALE
# ==========================================

if __name__ == "__main__":
    print("Sélectionnez une vidéo...")
    root = tk.Tk(); root.withdraw()
    video_path = filedialog.askopenfilename()
    root.destroy()
    if not video_path: exit()

    cap = cv2.VideoCapture(video_path)
    
    # Fenêtre et Callback souris
    cv2.namedWindow("Inspecteur MPEG")
    cv2.setMouseCallback("Inspecteur MPEG", on_mouse_click)
    
    prev_reconstructed = None
    frame_count = 0
    
    while True:
        # GESTION DU CLAVIER
        key = cv2.waitKey(10) & 0xFF
        if key == ord('q'): break
        if key == 32: # Espace
            state["paused"] = not state["paused"]
            # Si on relance, on quitte le mode inspection historique
            if not state["paused"]: 
                state["selected_idx"] = -1

        # LOGIQUE DE LECTURE (Seulement si non pause)
        if not state["paused"]:
            ret, frame = cap.read()
            if not ret: 
                # Boucle vidéo
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue

            # Prétraitement
            frame = cv2.resize(frame, (VISU_W, VISU_H))
            h, w, c = frame.shape
            pad_h, pad_w = (8 - h % 8) % 8, (8 - w % 8) % 8
            if pad_h or pad_w: frame = np.pad(frame, ((0, pad_h), (0, pad_w), (0, 0)), 'constant')
            
            frame_float = frame.astype(float)
            
            # === ENCODAGE ===
            is_iframe = (frame_count % GOP_SIZE == 0)
            frame_type = 'I' if is_iframe else 'P'
            
            if is_iframe:
                rec, zeros, total = process_image_color(frame_float)
                prev_reconstructed = rec
                
                # Visuels
                vis_resid = rec # Pour I-frame, on montre l'image entière
                vis_result = rec
            else:
                diff = frame_float - prev_reconstructed + 128
                rec_diff, zeros, total = process_image_color(diff)
                
                vis_resid = rec_diff # Ce qu'on voit au milieu (gris)
                
                # Reconstruction
                restored = prev_reconstructed + (rec_diff - 128)
                vis_result = restored
                prev_reconstructed = restored

            # Conversion uint8 pour affichage/stockage
            v_orig = frame
            v_resid = np.clip(vis_resid, 0, 255).astype(np.uint8)
            v_resul = np.clip(vis_result, 0, 255).astype(np.uint8)

            # Ajout Texte sur les images
            cv2.putText(v_orig, f"Source", (5,20), 0, 0.5, (255,255,255), 2)
            cv2.putText(v_resid, f"Stocke ({frame_type})", (5,20), 0, 0.5, (0,255,255), 2)
            cv2.putText(v_resul, f"Decode", (5,20), 0, 0.5, (0,255,0), 2)
            
            # === SAUVEGARDE HISTORIQUE ===
            # On stocke le tuple complet pour pouvoir revenir dans le temps
            state["history"].append( (frame_type, v_orig, v_resid, v_resul) )
            
            frame_count += 1
            
            # Images à afficher (Live)
            display_imgs = (v_orig, v_resid, v_resul)
            
        else:
            # EN PAUSE
            if state["selected_idx"] != -1:
                # Mode Historique : On récupère les images du passé
                item = state["history"][state["selected_idx"]]
                display_imgs = (item[1], item[2], item[3])
            else:
                # Pause simple (dernière image)
                item = state["history"][-1]
                display_imgs = (item[1], item[2], item[3])

        # === DESSIN FINAL ===
        # On passe l'index selectionné pour le surligner
        # Si on est en live (pas pause), l'index est -1
        idx_to_highlight = state["selected_idx"] if state["paused"] else len(state["history"]) - 1
        
        final_view = draw_interface(display_imgs, state["history"], idx_to_highlight)
        cv2.imshow("Inspecteur MPEG", final_view)

    cap.release()
    cv2.destroyAllWindows()