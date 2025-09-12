import cv2
import numpy as np
import math 
import matplotlib.pyplot as plt
import os 



import numpy as np

def downsample_2x2(img):
    """
    Slide a 2x2 mask across the image and build a coarse grid.
    For each 2x2 patch, mark as foreground (1) if enough pixels are >0.
    """
    rows, cols = img.shape
    h, w = 2, 2
    new_rows, new_cols = rows // h, cols // w
    new_img = np.zeros((new_rows, new_cols), dtype=np.uint8)
    thresh = h * w * 0.5  # at least half pixels active

    for i in range(0, rows, h):
        for j in range(0, cols, w):
            patch = img[i:i+h, j:j+w]
            count = np.count_nonzero(patch)
            if count >= thresh:
                new_img[i//h, j//w] = 1

    return new_img


def find_start(img): 
    # """Find the top-left foreground pixel to start contour tracing.""" 
    for i in range(len(img)): 
        for j in range(len(img[0])): 
            if img[i][j] == 1: 
                return (i, j) 
    return None
def freeman_chain_code(binary_img):
# """Extract Freeman chain code from a binary image (8-connectivity)."""
# Directions: E, NE, N, NW, W, SW, S, SE
    dirs = [(0,1), (-1,1), (-1,0), (-1,-1), (0,-1), (1,-1), (1,0), (1,1)]
    h, w = len(binary_img), len(binary_img[0])
    start = find_start(binary_img)
    if not start:
        return []

    contour = [start]
    codes = []
    curr = start
    prev_dir = 0 # starting direction guess

    while True:
        found = False
    # Search all 8 neighbors clockwise from (prev_dir-2)
        for d in [(prev_dir + k) % 8 for k in range(-2, 6)]:
            di, dj = dirs[d]
            ni, nj = curr[0] + di, curr[1] + dj
            if 0 <= ni < h and 0 <= nj < w and binary_img[ni][nj] == 1:
                codes.append(d)
                curr = (ni, nj)
                contour.append(curr)
                prev_dir = d
                found = True
                break
        if not found:
            break
        if curr == start:
            break

    return codes, contour

def detect_domes(chain_code, min_turn=2, min_len=5):
    """
    Improved dome detection:
    - Split contour into turning runs (ignore circular merge).
    - Each run with enough curvature + length counts as a dome.
    """
    if not chain_code:
        return 0
    n = len(chain_code)
    if n < 3:
        return 0

    # Compute turning differences
    diffs = []
    for i in range(n):
        a = chain_code[i]
        b = chain_code[(i+1) % n]
        d = (b - a) % 8
        if d > 4:
            d -= 8
        diffs.append(d)

    domes = 0
    turn_sum, arc_len, sign = 0, 0, 0

    for d in diffs:  
        if d == 0:
            # flat step, close current run
            if sign != 0 and abs(turn_sum) >= min_turn and arc_len >= min_len:
                domes += 1
            turn_sum, arc_len, sign = 0, 0, 0
        else:
            s = 1 if d > 0 else -1
            if sign == 0 or sign == s:
                sign = s
                turn_sum += d
                arc_len += 1
            else:
                # end of run
                if abs(turn_sum) >= min_turn and arc_len >= min_len:
                    domes += 1
                # start new run
                sign, turn_sum, arc_len = s, d, 1

    # count last run (but don't merge with first!)
    if sign != 0 and abs(turn_sum) >= min_turn and arc_len >= min_len:
        domes += 1

    return domes


folder_path = input("Enter folder path: ").strip()
dome_counts = []  # store results per image

for filename in os.listdir(folder_path):
    if filename.lower().endswith((".jpg", ".png", ".jpeg", ".bmp", ".tif")):
        file_path = os.path.join(folder_path, filename)
        img = cv2.imread(file_path)

        if img is None:
            print(f"❌ Failed to load {filename}")
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

        maskl = np.array([[255,255,255],[255,255,255]], dtype=np.uint8)  # horizontal 2-pixel mask
        smol = downsample_2x2(binary)
        code, ctr = freeman_chain_code(smol)
        # count horizontal lines
        domes = detect_domes(code, min_turn=2, min_len=5)
        dome_counts.append(domes)
        # print(f"{filename}: {count} lines")

# ✅ Plot histogram
plt.figure(figsize=(8,5))
plt.hist(dome_counts, bins=range(0, max(dome_counts)+2), edgecolor='black')
plt.title("Histogram of curved Line Counts")
plt.xlabel("Number of curved Lines per Image")
plt.ylabel("Frequency")
plt.show()

cv2.waitKey(0)
cv2.destroyAllWindows()