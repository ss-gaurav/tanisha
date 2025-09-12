import cv2
import numpy as np
import math 

def nothing(val):
    pass

def convolute(ker, img):        
    conv_img = []
    img = img.astype(np.int16)
    
    for row in img:
        
        crow = []
        i=0
        while (i<=len(row)-len(ker)):
            val=0
            for j in range(0,len(ker)):
                val+=ker[j]*row[i+j]
            crow.append(val)
            i+=1
        conv_img.append(crow)
    conv_img = np.array(conv_img,dtype=np.int16)
    return conv_img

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
    cv2.imshow("ws",gray)

    ker = [1,0,1]
    ker1 = [1,0,-1]
    
    conv_img = convolute(ker, gray)
    conv_img_norm = norm(conv_img)
    conv_img_uint8 = conv_img_norm.astype(np.uint8)
    # cv2.imshow("ws",conv_img_uint8)
    conv_img1 = convolute(ker1, gray)
    conv_img_norm1 = norm(conv_img1)
    conv_img_uint81 = conv_img_norm1.astype(np.uint8)
    # cv2.imshow("ws1",conv_img_uint81)
    conv_img_uint81 = cv2.resize(conv_img_uint81, (conv_img_uint8.shape[1], conv_img_uint8.shape[0]))

    stacked = np.hstack((conv_img_uint8,gray))

    cv2.imshow("ws", stacked)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
