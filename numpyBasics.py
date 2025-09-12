import cv2
import numpy as np
import math 

def nothing(val):
    pass

import numpy as np

def smooth_signal(arr, window_size=5):
    kernel = np.ones(window_size) / window_size
    return np.convolve(arr, kernel, mode='same')

def find_peaks_1d(arr, threshold=30, min_distance=2):
    smoothed = smooth_signal(arr)
    peaks = []
    for i in range(1, len(smoothed)-1):
        if smoothed[i] > smoothed[i-1] and smoothed[i] > smoothed[i+1] and smoothed[i] > threshold:
            peaks.append(i)
    
    # Merge close peaks
    if not peaks:
        return []
    merged_peaks = [peaks[0]]
    for p in peaks[1:]:
        if p - merged_peaks[-1] > min_distance:
            merged_peaks.append(p)
        else:
            # merge by choosing peak with higher value
            if smoothed[p] > smoothed[merged_peaks[-1]]:
                merged_peaks[-1] = p
    return merged_peaks



def edge_peaks_from_rows(gray_img, threshold=20):
    H, W = gray_img.shape
    edge_map = np.zeros_like(gray_img, dtype=np.uint8)
    for y in range(H):
        row = gray_img[y, :]
        diffs = np.abs(np.diff(row.astype(np.int16)))
        peaks = find_peaks_1d(diffs, threshold)
        for x in peaks:
            edge_map[y, x] = 255
    return edge_map

def edge_peaks_from_columns(gray_img, threshold=20):
    H, W = gray_img.shape
    edge_map = np.zeros_like(gray_img, dtype=np.uint8)
    for x in range(W):
        col = gray_img[:, x]
        diffs = np.abs(np.diff(col.astype(np.int16)))
        peaks = find_peaks_1d(diffs, threshold)
        for y in peaks:
            edge_map[y, x] = 255
    return edge_map
 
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
    
    frame_shape = frame.shape
    frame_dtype = frame.dtype

    #grayscale img

    gray = (0.1140 * frame[:, :, 0] +  # B
            0.5870 * frame[:, :, 1] +  # G
            0.2989 * frame[:, :, 2]    # R
            ).astype(np.uint8)
    import numpy as np

    

    # Assuming 'gray' is your grayscale uint8 image

    # finding the difference between consecutive row cells
    diff_x = np.abs(np.diff(gray.astype(np.int16), axis=1))  # shape: (H, W-1)
    edge_x = np.pad(diff_x, ((0, 0), (0, 1)), mode='constant')
    edge_x_disp = np.clip(edge_x, 0, 255).astype(np.uint8)
    cv2.imshow("ws", edge_x_disp)

    cv2.imshow("ws", edge_x)

    edges_h = edge_peaks_from_rows(gray, threshold=25)
    edges_v = edge_peaks_from_columns(gray, threshold=25)

# Combine both (logical OR)
    edges_combined = np.maximum(edges_h, edges_v)
    cv2.imshow("ws", edges_combined)


    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
