import cv2
import numpy as np
import math 
import matplotlib.pyplot as plt
import os 

global no_of_iterations

# from skimage.morphology import skeletonize
# from skimage import data
# import matplotlib.pyplot as plt
# from skimage.util import invert

# def dilation(img, mask):
#     # Pad with 1 row/col of zeros
#     padded = np.pad(img, pad_width=1, mode='constant', constant_values=0)
#     rows, cols = img.shape
#     dilated_img = img.copy()
#     for i in range(0,rows-2):
#         for j in range(0,cols-2):
#             central_element = [i+1,j+1]
#             y = 0
#             for i1 in range(0,3):
#                 for j1 in range(0,3):
#                     if (img[i+i1][j+j1]==mask[i1][j1]):
#                         dilated_img[central_element] = 255
#                         y=1 
#                         break
#             if (y==0): dilated_img[central_element] = 0
#     return dilated_img

# def erosion(img, mask):
#     # padded = np.pad(img, pad_width=1, mode='constant', constant_values=0)
#     rows, cols = img.shape
#     eroded_img = img.copy()
#     for i in range(0,rows-2):
#         for j in range(0,cols-2):
#             central_element = [i+1,j+1]
#             y = 0
#             for i1 in range(0,3):
#                 for j1 in range(0,3):
#                     if (img[i+i1][j+j1]!=mask[i1][j1]):
#                         eroded_img[central_element] = 0
#                         y=1 
#                         break
#             if (y==0): eroded_img[central_element] = 255
#     return eroded_img


def dilation(img, mask):
    n = len(mask)
    rows, cols = img.shape
    padded = np.pad(img, pad_width=1, mode='constant', constant_values=0)
    dilated_img = np.zeros_like(img)

    for i in range(rows):
        for j in range(cols):
            # Check if any pixel under the mask is 255
            for i1 in range(n):
                for j1 in range(n):
                    if mask[i1, j1] == 1 and padded[i + i1, j + j1] == 255:
                        dilated_img[i, j] = 255
                        break
                if dilated_img[i, j] == 255:
                    break
    return dilated_img

def erosion(img, mask):
    n = len(mask)
    rows, cols = img.shape
    padded = np.pad(img, pad_width=1, mode='constant', constant_values=0)
    eroded_img = np.zeros_like(img)

    for i in range(rows):
        for j in range(cols):
            fits = True
            for i1 in range(n):
                for j1 in range(n):
                    if mask[i1, j1] == 1 and padded[i+i1, j+j1] != 255:
                        fits = False
                        break
                if not fits:
                    break
            if fits:
                eroded_img[i, j] = 255
    return eroded_img

def erosion_d(img, mask):
    """
    1D horizontal and vertical erosion with mask of 1s
    """
    n = len(mask)
    rows, cols = img.shape
    padded = np.pad(img, pad_width=n-1, mode='constant', constant_values=0)
    eroded_img = np.zeros_like(img)

    # Horizontal erosion
    for i in range(rows):
        for j in range(cols):
            fits = True
            for k in range(n):
                if mask[k] == 1 and padded[i + n//2, j + k] != 255:
                    fits = False
                    break
            if fits:
                eroded_img[i, j] = 255

    # Vertical erosion
    temp_img = eroded_img.copy()
    for i in range(rows):
        for j in range(cols):
            fits = True
            for k in range(n):
                if mask[k] == 1 and temp_img[i + k, j] != 255:
                    fits = False
                    break
            if fits:
                eroded_img[i, j] = 255

    return eroded_img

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

def vlines(img, mask):
    rows, cols = img.shape
    h, w = mask.shape
    count = 0

    for j in range(cols - w + 1):  # slide horizontally (fix column window)
        line_length = 0
        max_length = 0
        for i in range(rows - h + 1):  # slide vertically
            patch = img[i:i+h, j:j+w]
            if np.array_equal(mask, patch):
                line_length += 1
            else:
                max_length = max(max_length, line_length)
                line_length = 0
        max_length = max(max_length, line_length)  # last stretch
        if max_length > 5:  # found a long-enough vertical line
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





# Load image
# img = cv2.imread("/Users/tanisha/Downloads/archive-2/trainingSet/trainingSet/0/img_1.jpg")
# img = cv2.imread("/Users/tanisha/Downloads/archive-2/trainingSet/trainingSet/3/img_240.jpg") #3
# img = cv2.imread("/Users/tanisha/Downloads/archive-2/trainingSet/trainingSet/7/img_76.jpg") #7


# if img is None:
#     print("❌ Failed to load image")
# else:
#     no_of_iterations = 0
#     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#     _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
#     cv2.imshow("ws0", binary)
#     # mask = np.array([[0,1,0],
#                 #  [1,1,1],
#                 #  [0,1,0]], dtype=np.uint8)
#     mask = np.array([[1,1],[1,1]],dtype=np.uint8)
#     maskl = np.array([[255,255],[255,255]],dtype=np.uint8)
#     mask_d = np.array([1,1],dtype=np.uint8)
#     dilated_img = dilation(binary, mask)
#     eroded_img = (erosion(binary, mask))
#     eroded_img_f = erosion_d(eroded_img, mask_d)
#     eroded_img1 = erosion(dilated_img, mask)
#     eroded_img1_f = erosion_d(eroded_img1, mask_d)
#     lines_img = lines(binary,maskl)
#     print(hlines(lines_img,maskl))
#     # skeleton_img = skeletonize(binary, mask)
    # print (no_of_iterations)
    # cv2.imshow("d", dilated_img)
    # cv2.imshow("e", eroded_img)
    # cv2.imshow("eif",eroded_img_f)
    # cv2.imshow("de", eroded_img1)
    # cv2.imshow("def", eroded_img1_f)
    cv2.imshow("lines",lines_img)

folder_path = "/Users/tanisha/Downloads/archive-2/trainingSet/trainingSet/7"
vlines_counts = []  # store results per image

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
        maskh = np.array([[255,255,255],[255,255,255]], dtype=np.uint8)  # horizontal 2-pixel mask
        maskv = np.array([[255,255],[255,255],[255,255]], dtype=np.uint8)

        # new_bry = lines(binary, mask2)
        # count horizontal lines
        count = vlines_merged(binary, maskv, 6)
        vlines_counts.append(count)
        print(f"{filename}: {count} lines")

# ✅ Plot histogram
plt.figure(figsize=(8,5))
plt.hist(vlines_counts, bins=range(0, max(vlines_counts)+2), edgecolor='black')
plt.title("Histogram of vertical Line Counts")
plt.xlabel("Number of vertical Lines per Image")
plt.ylabel("Frequency")
plt.show()

cv2.waitKey(0)
cv2.destroyAllWindows()

        

                