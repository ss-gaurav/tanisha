import cv2
import numpy as np
import math 
import matplotlib.pyplot as plt
import os
from collections import deque


def check_0689(lmin,lmax,img_top,img_bottom):
    hole_center = (lmin + lmax) // 2
    digit_center = (img_top + img_bottom) // 2
    
    if abs(hole_center - digit_center) <= 2:   # hole is centered
        return 0
    elif (hole_center<digit_center):
        return 9
    else:
        return 6
    
def check_147(img,maskl,maskv):
    new_img = lines(img, maskl)
    h_lines = hlines(img, maskl)
    v_lines = vlines_merged(img, maskv, 6)
    if (v_lines==1 and h_lines==0): return 1
    elif (v_lines==1 and h_lines==1): return 7
    elif (v_lines == 2 and h_lines==1): return 4
    else:
        return 10

def lines(img, mask):
    new_img = np.zeros_like(img)
    rows, cols = img.shape
    h,w = mask.shape
    thresh = h*w*0.7

    for i in range(0,rows-h):
        for j in range(0,cols-w):
            count = 0
            for a in range(0,h):
                for b in range(0,w):
                    if img[i+a][j+b]==255: count+=1
            if (count>=thresh): 
                for a in range(0,h):
                    for b in range(0,w):
                        new_img[i+a][j+b]=255
    
    return new_img

def hlines(img, mask):
    rows, cols = img.shape
    h, w = mask.shape
    count = 0

    for i in range(rows - h + 1):  # slide vertically
        line_length = 0
        max_length = 0
        for j in range(cols - w + 1):  # slide horizontally
            patch = img[i:i+h, j:j+w]
            if np.array_equal(mask, patch):
                line_length += 1
            else:
                max_length = max(max_length, line_length)
                line_length = 0
        max_length = max(max_length, line_length)  # last stretch
        if max_length > 3:  # found a long-enough horizontal line
            count += 1

    return count

def vlines_merged(img, mask, min_run):
    """
    Count vertical lines by merging adjacent columns.
    img: binary image (0/1 or 0/255)
    mask: vertical mask to match
    min_run: minimum vertical pixels to consider a column active
    """
    if img.max() > 1:
        img = (img > 0).astype(np.uint8)

    rows, cols = img.shape
    h, w = mask.shape
    active_cols = []

    for j in range(cols - w + 1):
        found = False
        for i in range(rows - h + 1):
            patch = img[i:i+h, j:j+w]
            if np.count_nonzero(patch) >= min_run:  # column has enough pixels
                found = True
                break
        if found:
            active_cols.append(j)

    # Merge consecutive active columns
    if not active_cols:
        return 0

    count = 1
    for i in range(1, len(active_cols)):
        if active_cols[i] != active_cols[i-1] + 1:
            count += 1

    return count


def bfs(vis, img, start):
    rows, cols = img.shape
    vis[start[0]][start[1]] = 1
    on_border = False

    dx = [1, -1, 0, 0, 1, 1, -1, -1]
    dy = [0, 0, 1, -1, 1, -1, 1, -1]

    q = deque()
    q.append(start)

    # Initialize vertical extremes with starting point
    min_y = start[0]   # topmost row
    max_y = start[0]   # bottommost row

    while q:
        x, y = q.popleft()
        # Update extremes
        min_y = min(min_y, x)
        max_y = max(max_y, x)

        for k in range(8):
            nx, ny = x + dx[k], y + dy[k]
            if 0 <= nx < rows and 0 <= ny < cols and img[nx, ny] == 0 and not vis[nx][ny]:
                if nx == 0 or ny == 0 or nx == rows - 1 or ny == cols - 1:
                    on_border = True
                vis[nx][ny] = 1
                q.append((nx, ny))

    return not on_border, min_y, max_y

def solve(img,maskl,maskv):
    rows, cols = img.shape
    vis = [[0] * cols for _ in range(rows)]
    cc = 0

    # find topmost and bottommost white pixel rows
    img_top = 0
    img_bottom = 0

    for i in range(rows):
        for j in range(cols):
            if img[i, j] == 255:
                img_top = i
                break
        else:
            continue
        break   # exit outer loop too

    for i in reversed(range(rows)):
        for j in range(cols):
            if img[i, j] == 255:
                img_bottom = i
                break
        else:
            continue
        break   # exit outer loop too

    lmin = 0
    lmax = 0

    for i in range(rows):
        for j in range(cols):
            if img[i, j] == 0 and not vis[i][j]:
                chk = bfs(vis, img, (i, j))
                if chk[0] == 1:       
                    cc += 1
                    lmin = chk[1]
                    lmax = chk[2]

    # classification for 0, 6, 9
    if cc == 1:  # has a single hole
        return check_0689(lmin,lmax,img_top,img_bottom)
    elif cc==2:
        return 8
    else:
        return check_147(img,maskl,maskv)

folder_path = "/Users/tanisha/Downloads/archive-2/trainingSet/trainingSet/4"
expected = 4
correct = 0
incorrect = 0
for filename in os.listdir(folder_path):

    if filename.lower().endswith((".jpg", ".png", ".jpeg", ".bmp", ".tif")):
        file_path = os.path.join(folder_path, filename)
        img = cv2.imread(file_path)

        if img is None:
            print(f"❌ Failed to load {filename}")
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        mask3 = np.array([[255,255,255],[255,255,255],[255,255,255]], dtype=np.uint8)
        mask2 = np.array([[255,255],[255,255],[255,255]], dtype=np.uint8)
        maskl = np.array([[255,255,255],[255,255,255]], dtype=np.uint8)  # horizontal 2-pixel mask
        maskv = np.array([[255,255],[255,255],[255,255]], dtype=np.uint8)
        ans = solve(binary, maskl, maskv)
        if (ans==expected):
            correct+=1
        else:
            incorrect+=1
        
print (correct, incorrect)
