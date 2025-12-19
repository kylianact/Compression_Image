import numpy as np
import cv2
import matplotlib.pyplot as plt
from scipy.fftpack import dct, idct
import tkinter as tk
from tkinter import filedialog

# Configuration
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
FORCE = 5
Q_MATRIX = Q_BASE * FORCE
VARIANCE_THRESHOLD = 50

# Fonctions DCT
def dct2(block):
    return dct(dct(block.T, norm='ortho').T, norm='ortho')

def idct2(block):
    return idct(idct(block.T, norm='ortho').T, norm='ortho')

# Zigzag
def get_zigzag_order():
    solution = [[] for _ in range(15)]
    for i in range(8):
        for j in range(8):
            s = i + j
            if s % 2 == 0:
                solution[s].insert(0, (i, j))
            else:
                solution[s].append((i, j))
    return [item for sublist in solution for item in sublist]

ZIGZAG_INDICES = get_zigzag_order()

def zigzag_scan(block):
    return np.array([block[i, j] for i, j in ZIGZAG_INDICES])

def inverse_zigzag(vector):
    block = np.zeros((8, 8))
    for idx, (i, j) in enumerate(ZIGZAG_INDICES):
        block[i, j] = vector[idx]
    return block

# RLE
def rle_encode(arr):
    encoded = []
    i = 0
    while i < len(arr):
        if arr[i] == 0:
            count = 0
            while i + count < len(arr) and arr[i + count] == 0:
                count += 1
            encoded.append((0, count))
            i += count
        else:
            encoded.append(arr[i])
            i += 1
    return encoded

def rle_decode(encoded_seq):
    decoded = []
    for item in encoded_seq:
        if isinstance(item, tuple):
            decoded.extend([0] * item[1])
        else:
            decoded.append(item)
    if len(decoded) < 64:
        decoded.extend([0] * (64 - len(decoded)))
    return np.array(decoded[:64])

# Compression/Décompression bloc
def compress_block_dct(block):
    block = block - 128
    dct_block = dct2(block)
    quantized = np.round(dct_block / Q_MATRIX)
    vector = zigzag_scan(quantized)
    encoded = rle_encode(vector)
    return encoded, quantized

def decompress_block_dct(encoded_data):
    vector = rle_decode(encoded_data)
    quantized = inverse_zigzag(vector)
    dct_block = quantized * Q_MATRIX
    block = idct2(dct_block)
    return block + 128

# Compression Standard
def compress_standard_full(img):
    h, w = img.shape
    pad_h, pad_w = (8 - h % 8) % 8, (8 - w % 8) % 8
    img_padded = np.pad(img, ((0, pad_h), (0, pad_w)), 'constant')
    new_h, new_w = img_padded.shape
    reconstructed = np.zeros((new_h, new_w))
    total_size = 0
    for i in range(0, new_h, 8):
        for j in range(0, new_w, 8):
            block = img_padded[i:i+8, j:j+8].astype(float)
            encoded, _ = compress_block_dct(block)
            reconstructed[i:i+8, j:j+8] = decompress_block_dct(encoded)
            total_size += len(encoded)
    return np.clip(reconstructed, 0, 255), total_size

# Compression avec déduplication
def compress_dedup_full(img):
    h, w = img.shape
    pad_h, pad_w = (8 - h % 8) % 8, (8 - w % 8) % 8
    img_padded = np.pad(img, ((0, pad_h), (0, pad_w)), 'constant')
    new_h, new_w = img_padded.shape
    stream = []
    prev_quantized = None
    blocks_skipped = 0
    total_blocks = 0
    total_size = 0

    for i in range(0, new_h, 8):
        for j in range(0, new_w, 8):
            block = img_padded[i:i+8, j:j+8].astype(float)
            total_blocks += 1
            block_centered = block - 128
            dct_b = dct2(block_centered)
            quantized = np.round(dct_b / Q_MATRIX)
            if prev_quantized is not None and np.array_equal(quantized, prev_quantized):
                stream.append("SKIP")
                blocks_skipped += 1
                total_size += 1
            else:
                vector = zigzag_scan(quantized)
                encoded = rle_encode(vector)
                stream.append(encoded)
                prev_quantized = quantized
                total_size += len(encoded)

    reconstructed = np.zeros((new_h, new_w))
    prev_block_rec = np.zeros((8, 8))
    block_iter = iter(stream)
    for i in range(0, new_h, 8):
        for j in range(0, new_w, 8):
            data = next(block_iter)
            if data == "SKIP":
                reconstructed[i:i+8, j:j+8] = prev_block_rec
            else:
                rec_blk = decompress_block_dct(data)
                reconstructed[i:i+8, j:j+8] = rec_blk
                prev_block_rec = rec_blk
    return np.clip(reconstructed, 0, 255), total_size, blocks_skipped, total_blocks

# Quadtree
class QuadtreeNode:
    def __init__(self, x, y, size, color=None, is_leaf=False, dct_data=None):
        self.x, self.y, self.size = x, y, size
        self.color = color
        self.is_leaf = is_leaf
        self.dct_data = dct_data
        self.children = []

def build_quadtree(img, x, y, size):
    block = img[y:y+size, x:x+size]
    variance = np.var(block)
    if size == 8:
        encoded, _ = compress_block_dct(block.astype(float))
        return QuadtreeNode(x, y, size, is_leaf=True, dct_data=encoded)
    elif variance < VARIANCE_THRESHOLD:
        return QuadtreeNode(x, y, size, is_leaf=True, color=np.mean(block))
    else:
        node = QuadtreeNode(x, y, size, is_leaf=False)
        h = size // 2
        node.children = [
            build_quadtree(img, x, y, h),
            build_quadtree(img, x+h, y, h),
            build_quadtree(img, x, y+h, h),
            build_quadtree(img, x+h, y+h, h)
        ]
        return node

def reconstruct_quadtree(node, img_out):
    if node.is_leaf:
        if node.dct_data is not None:
            img_out[node.y:node.y+node.size, node.x:node.x+node.size] = decompress_block_dct(node.dct_data)
        else:
            img_out[node.y:node.y+node.size, node.x:node.x+node.size] = node.color
    else:
        for child in node.children:
            reconstruct_quadtree(child, img_out)

def calculate_quadtree_size(node):
    if node.is_leaf:
        return len(node.dct_data) if node.dct_data is not None else 1
    return sum(calculate_quadtree_size(c) for c in node.children) + 1

def draw_quadtree_overlay(node, img_rgb):
    if node.is_leaf:
        if node.dct_data is None:
            x, y, s = node.x, node.y, node.size
            cv2.rectangle(img_rgb, (x, y), (x+s, y+s), (0, 255, 0), 1)
    else:
        for child in node.children:
            draw_quadtree_overlay(child, img_rgb)

# Stats
def get_stats_string(size_bytes, original_size):
    size_kb = size_bytes / 1024
    ratio = original_size / size_bytes if size_bytes > 0 else 0
    return f"Poids: {size_kb:.1f} Ko | Ratio: {ratio:.1f}:1"

# Programme principal
if __name__ == "__main__":
    root = tk.Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename()
    root.destroy()
    if not file_path:
        exit()

    img_orig = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
    dim = 512
    img_orig = cv2.resize(img_orig, (dim, dim))
    orig_size = dim * dim

    img_std, size_std = compress_standard_full(img_orig)
    img_dedup, size_dedup, skipped, total = compress_dedup_full(img_orig)

    qt_root = build_quadtree(img_orig, 0, 0, dim)
    img_quad = np.zeros((dim, dim))
    reconstruct_quadtree(qt_root, img_quad)
    size_quad = calculate_quadtree_size(qt_root)

    img_visu = cv2.cvtColor(img_quad.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    draw_quadtree_overlay(qt_root, img_visu)

    plt.figure(figsize=(14, 9))

    ax1 = plt.subplot(2, 3, 1)
    ax1.set_title("ORIGINALE")
    ax1.imshow(img_orig, cmap='gray')
    ax1.set_xlabel(f"Poids: {orig_size/1024:.1f} Ko (Référence)", fontsize=11, fontweight='bold')
    ax1.set_xticks([]), ax1.set_yticks([])

    ax2 = plt.subplot(2, 3, 2)
    ax2.set_title("STANDARD (JPEG)")
    ax2.imshow(img_std, cmap='gray')
    ax2.set_xlabel(get_stats_string(size_std, orig_size), fontsize=11, fontweight='bold', color='blue')
    ax2.set_xticks([]), ax2.set_yticks([])

    ax3 = plt.subplot(2, 3, 3)
    ax3.set_title("DÉDUPLICATION")
    ax3.imshow(img_dedup, cmap='gray')
    ax3.set_xlabel(get_stats_string(size_dedup, orig_size) + f"\n(Skip: {100*skipped/total:.0f}%)", fontsize=11, fontweight='bold', color='purple')
    ax3.set_xticks([]), ax3.set_yticks([])

    ax4 = plt.subplot(2, 3, 5)
    ax4.set_title("QUADTREE (Variable)")
    ax4.imshow(img_quad, cmap='gray')
    ax4.set_xlabel(get_stats_string(size_quad, orig_size), fontsize=11, fontweight='bold', color='green')
    ax4.set_xticks([]), ax4.set_yticks([])

    ax5 = plt.subplot(2, 3, 6)
    ax5.set_title("STRUCTURE QUADTREE")
    ax5.imshow(cv2.cvtColor(img_visu, cv2.COLOR_BGR2RGB))
    ax5.set_xlabel("Vert = Zones Moyennées\nRouge = Zones DCT", fontsize=9)
    ax5.set_xticks([]), ax5.set_yticks([])

    plt.subplot(2, 3, 4).axis('off')
    plt.tight_layout()
    plt.show()