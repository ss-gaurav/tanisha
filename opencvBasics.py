# import cv2

# # Open the default webcam (0 = default camera, 1 = external if plugged in)
# cap = cv2.VideoCapture(0)

# if not cap.isOpened():
#     print("Cannot access camera")
#     exit()



# while True:
#     ret, frame = cap.read()
#     height, width = frame.shape[:2]
#     #resize = cv2.resize(frame, (width//2, height//2))
    # gs = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # _, bry = cv2.threshold(gs, 50, 255, cv2.THRESH_BINARY)
#     # for y in range(height):
#     #     for x in range(width):
#     #         if gs[y, x]>=50:
#     #             gs[y, x] = 255
#     #         else:
#     #             gs[y, x] = 0

#     #print (frame.shape)
#     circles = cv2.HoughCircles(
#         bry,
#         cv2.HOUGH_GRADIENT,
#         dp=1,
#         minDist=100,      
#         param1=100,         
#         param2=40,       
#         minRadius=30,       
#         maxRadius=60
#     )

# # Draw only the first detected circle
#     if circles is not None:
#         circles = np.uint16(np.around(circles))
#         x, y, r = circles[0][0]
#         cv2.circle(output, (x, y), r, (0, 255, 0), 2)  # Circle outline
#         cv2.circle(output, (x, y), 2, (0, 0, 255), 3)  # Center point

#     # Show result
#     cv2.imshow('Detected Circle', output)

#     if not ret:
#         print("Failed to grab frame")
#         break

#     # Show the webcam feed
#     cv2.imshow("Webcam", bry)
#     #cv2.imshow("resized", frame)
#     #cv2.imshow("Grayscale", gray) 


#     # Press 'q' to quit
#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

# print("Original:", (height, width), "Resized:", resize.shape[:2])

# cap.release()
# cv2.destroyAllWindows()

import cv2
import numpy as np
import math 

def nothing(val):
    pass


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

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 5)
    _, bry = cv2.threshold(gray, thresh_value, 255, cv2.THRESH_BINARY_INV)


    ctrf = frame
    edges = cv2.Canny(gray, 50, 150)
    ctrs, _ = cv2.findContours(bry, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print (ctrs)
    for ctr in ctrs:
        area = cv2.contourArea(ctr)
        if area < 200 or area > 20000:   # tune this range
            continue
        M = cv2.moments(ctr)
        cx = 0
        cy = 0
        if M['m00'] != 0:  # avoid division by zero
            cx = int(M['m10']/M['m00'])
            cy = int(M['m01']/M['m00'])
        mind = 10000000
        maxd = 0
        for pt in ctr:
            dist = math.sqrt((pt[0][0]-cx)**2 + (pt[0][1]-cy)**2)
            if (mind>dist): mind = dist
            elif (maxd<dist): maxd = dist
        if (maxd-mind<=thresh_value):
            cv2.drawContours(ctrf, [ctr], -1, (0,255,0), 2)

    
    # cv2.imshow("Edges", edges)
    # cv2.imshow("gray", gray)
    # cv2.imshow("bry", bry)

    # for ctr in ctrs:
    #     epsilon = 0.04*cv2.arcLength(ctr, True)
    #     approx = cv2.approxPolyDP(ctr, epsilon, True)
    #     sides = len(approx)
    #     if (sides==4):
    #         label = 'quad'
    #         # cv2.drawContours(ctrf, ctr, -1, (0,255,0), 2)

    #     else:
    #         label = 'circcle'
    #     # print(label)
    #     # cv2.putText(ctrf,label,(1,1),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2)

    cv2.imshow("ws", ctrf)
    # cv2.imshow("Threshold", th)
    # cv2.imshow("Detected Circles", output)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()