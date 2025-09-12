import cv2
import numpy as np
import math 

def nothing(val):
    pass

def convolute2D(ker, img):
    img = img.astype(np.int16)
    H, W = img.shape
    kh, kw = len(ker), len(ker[0])
    pad_h = kh // 2
    pad_w = kw // 2

    # Pad image with zeros on all sides
    padded = np.pad(img, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant', constant_values=0)

    conv_img = []

    for i in range(H):
        row = []
        for j in range(W):
            val = 0
            for ki in range(kh):
                for kj in range(kw):
                    val += ker[ki][kj] * padded[i + ki][j + kj]
            row.append(val)
        conv_img.append(row)

    return np.array(conv_img, dtype=np.int16)

def norm(mat):
    H, W = mat.shape
    mini = mat.min()

    if mini < 0:
        mat = mat - mini  # shift entire matrix to be non-negative

    maxi = mat.max()
    if maxi == 0:
        return mat

    factor = maxi / 255.0
    mat = mat / factor

    return mat





cap = cv2.VideoCapture(0)

cv2.namedWindow("ws")
cv2.createTrackbar("Threshold", "ws", 0, 255, nothing)



if not cap.isOpened():
    print("❌ Cannot access camera")
    exit()

while True:
    
    thresh_value = cv2.getTrackbarPos("Threshold", "ws")
    ret, frame = cap.read()
    if not ret:
        break
    height, width = frame.shape[:2]
    resize = cv2.resize(frame, (width//2, height//2))
    frame_shape = frame.shape
    frame_dtype = frame.dtype

    #grayscale img

    gray = (0.1140 * frame[:, :, 0] +  # B
            0.5870 * frame[:, :, 1] +  # G
            0.2989 * frame[:, :, 2]    # R
            ).astype(np.uint8)
    # cv2.imshow("ws",gray)

   
    # ker = [[1,1,1],[1,1,1],[1,1,1]]         #blur       (averages out)
    # ker = [[-1,-1,-1],[-1,9,-1],[-1,-1,-1]]          #sharpen        (increase intensity of middle pixel and subtract remaining - edges max effect)
    # # ker = [[0,-1,0],[-1,5,-1],[0,-1,0]]         #sharpen           (same but only horizontal and vertical accounted)
    ker = [[0,-1,0],[-1,4,-1],[0,-1,0]]         #edge detection         (same as sharpen, just the low intensity ones become black)

    
    cimg = convolute2D(ker,gray)
    cimgn = norm(cimg)
    cimgnu = cimgn.astype(np.uint8)
    stacked = np.hstack((gray,cimgnu))
    cv2.imshow("ws", stacked)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
