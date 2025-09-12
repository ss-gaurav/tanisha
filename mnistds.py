import cv2
import numpy as np
import math 
import matplotlib.pyplot as plt

# # def (img):


# import cv2
# import numpy as np
# from collections import deque

# def bfs(vis,img,node,cc):
#     vis[node]=1
#     on_border = 0
#     rows, cols = img.shape
#     dx = [1, -1, 0, 0, 1, 1, -1, -1]
#     dy = [0, 0, 1, -1, 1, -1, 1, -1]

#     q=[]
#     q.append(node)

#     while not q.empty():
#         node = q.front()
#         q.pop_front()
#         for i in range(0,8):
#             x = node[0]+dx[i]
#             y=node[1]+dy[i]
#             if (x < rows and y < cols and x >= 0 and y >= 0 and img[x, y] == 0 and vis[x, y] != 1):
#                 if (x==0 or y==0 or x==rows-1 or y==cols-1):
#                     on_border = 1
#                 q.push([x,y])
#                 vis[x,y]=1
    
#     if (on_border==1): return 0
#     else: return 1


                

# def ccs(img):
#     # 255 = white = water, 0 = land = black
#     rows, cols = img.shape
#     vis = [[0] * cols for _ in range(rows)] 
#     cc = 0
    
#     q = []
#     for i in range(1,rows):
#         for j in range(1,cols):
#             if (img[i,j]==0 & vis[i,j]==0):
#                 #check begins
#                 cc=cc+bfs(vis,img,[i,j],cc)

#     return cc



   
# # Load an image from file
# img = cv2.imread("/Users/tanisha/Downloads/archive-2/trainingSet/trainingSet/0/img_1.jpg")   #0
# # img = cv2.imread("/Users/tanisha/Downloads/archive-2/trainingSet/trainingSet/3/img_13.jpg") #3
# # Check if image loaded properly 
# if img is None:
#     print("❌ Failed to load image")
# else:
#     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#     _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
#     c = ccs(binary)
#     print(c)

# cv2.imshow("Loaded Image", binary)

# # Wait until you press a key, then close
# cv2.waitKey(0)
# cv2.destroyAllWindows()
import cv2
import numpy as np
from collections import deque
import os
from collections import deque
import matplotlib.pyplot as plt


def bfs(vis, img, start):
    rows, cols = img.shape
    vis[start[0]][start[1]] = 1
    on_border = False

    dx = [1, -1, 0, 0, 1, 1, -1, -1]
    dy = [0, 0, 1, -1, 1, -1, 1, -1]

    q = deque()
    q.append(start)

    while q:
        x, y = q.popleft()
        for k in range(8):
            nx, ny = x + dx[k], y + dy[k]
            if 0 <= nx < rows and 0 <= ny < cols and img[nx, ny] == 0 and not vis[nx][ny]:
                if nx == 0 or ny == 0 or nx == rows - 1 or ny == cols - 1:
                    on_border = True
                vis[nx][ny] = 1
                q.append((nx, ny))

    return not on_border   # True if it's a closed component
def horlines(img):
    rows, cols = img.shape
    hl=0
    for i in range (0,rows):
        count = 0
        cont = 0
        for j in range (0,cols):
            if img[i][j]==255 and cont==1:
                count +=1
            elif img[i][j]==0 and cont==1:
                cont=0
                if (count>=7): hl+=1
            elif img[i][j]==255 and cont==0:
                cont = 1
                count = 1
            else:
                continue
    return hl

def verlines(img):
    rows, cols = img.shape
    vl=0
    for j in range (0,cols):
        count = 0
        cont = 0
        for i in range (0,rows):
            if img[i][j]==255 and cont==1:
                count +=1
            elif img[i][j]==0 and cont==1:
                cont=0
                if (count>=7): vl+=1
            elif img[i][j]==255 and cont==0:
                cont = 1
                count = 1
            else:
                continue
    return vl
            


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


def ccs(img):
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
        hole_center = (lmin + lmax) // 2
        digit_center = (img_top + img_bottom) // 2
        
        if abs(hole_center - digit_center) <= 2:   # hole is centered
            return 0
        elif (hole_center<digit_center):
            return 9
        else:
            return 6
    if cc==2:
        return 8
    
    if cc == 0:
        hl = horlines(img)
        vl = verlines(img)
        return [hl,vl]
         

            

    return [10,10]




# Load image
# img = cv2.imread("/Users/tanisha/Downloads/archive-2/trainingSet/trainingSet/0/img_1.jpg")
# img = cv2.imread("/Users/tanisha/Downloads/archive-2/trainingSet/trainingSet/3/img_13.jpg") #3

# if img is None:
#     print("❌ Failed to load image")
# else:
#     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#     _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

#     count = ccs(binary)
#     print("Closed components (not touching border):", count)

#     cv2.imshow("Loaded Image", binary)
#     cv2.waitKey(0)
#     cv2.destroyAllWindows()
# folder_path = input("Enter folder path: ").strip()

# true_answer = int(input("Enter the true number of closed components: "))

# right = 0
# wrong = 0

# for filename in os.listdir(folder_path):
#     if filename.lower().endswith((".jpg", ".png", ".jpeg")):
#         file_path = os.path.join(folder_path, filename)
#         img = cv2.imread(file_path)

#         if img is None:
#             print(f"❌ Failed to load {filename}")
#             continue

#         gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#         _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

#         count = ccs(binary)

#         if count == true_answer:
#             # print(f"✅ {filename}: {count} (Correct)")
#             right += 1
#         else:
#             # print(f"❌ {filename}: {count} (Expected {true_answer})")
#             wrong += 1

# print("\nSummary:")
# print("Right:", right)
# print("Wrong:", wrong)

folder_path = input("Enter folder path: ").strip()

hl = int(input("Enter the horizontal lines: "))
vl = int(input("Enter the vertical lines: "))

righth = 0
wrongh = 0
rightv = 0
wrongv = 0

for filename in os.listdir(folder_path):
    if filename.lower().endswith((".jpg", ".png", ".jpeg")):
        file_path = os.path.join(folder_path, filename)
        img = cv2.imread(file_path)

        if img is None:
            print(f"❌ Failed to load {filename}")
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

        ans = ccs(binary)

        if ans[0] == hl:
            # print(f"✅ {filename}: {count} (Correct)")
            righth += 1
        else:
            # print(f"❌ {filename}: {count} (Expected {true_answer})")
            wrongh += 1
        
        if ans[1] == vl:
            # print(f"✅ {filename}: {count} (Correct)")
            rightv += 1
        else:
            # print(f"❌ {filename}: {count} (Expected {true_answer})")
            wrongv += 1

print("\nSummary:")
print("Righth:", righth)
print("Wrongh:", wrongh)
print("Rightv:", rightv)
print("Wrongv:", wrongv)

# folder_path = input("Enter folder path: ").strip()
# results = []
# filenames = []

# for filename in os.listdir(folder_path):
#     if filename.lower().endswith((".jpg", ".png", ".jpeg", ".bmp", ".tif")):
#         file_path = os.path.join(folder_path, filename)
#         img = cv2.imread(file_path)

#         if img is None:
#             print(f"❌ Failed to load {filename}")
#             continue

#         gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#         _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

#         value = anscc1(binary)   # call your function here
#         results.append(value)
#         filenames.append(filename)

#         # print(f"{filename}: {value}")

# # --- Plot results ---
# plt.figure(figsize=(12,6))
# plt.plot(results, marker='o', linestyle='-')
# plt.title("Function values for each image")
# plt.xlabel("Image index")
# plt.ylabel("Function output")
# plt.grid(True)
# plt.show()
import os
import cv2
from collections import deque

def horlines(img): 
    rows, cols = img.shape 
    hl=0 
    for i in range (0,rows): 
        count = 0 
        cont = 0 
        for j in range (0,cols):
            if img[i][j]==255 and cont==1:
                count +=1 
            elif img[i][j]==0 and cont==1: 
                cont=0 
                if (count>=7): hl+=1 
            elif img[i][j]==255 and cont==0: 
                cont = 1 
                count = 1 
                
            else: 
                continue 
    return hl 

def verlines(img): 
    rows, cols = img.shape 
    vl=0
    for j in range (0,cols): 
        count = 0 
        cont = 0 
        for i in range (0,rows): 
            if img[i][j]==255 and cont==1: 
                count +=1 
            elif img[i][j]==0 and cont==1: 
                cont=0 
                if (count>=10): vl+=1 
            elif img[i][j]==255 and cont==0: 
                cont = 1 
                count = 1 
            else: continue 
    return vl

# BFS function for connected components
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

def ccs(img):
    rows, cols = img.shape
    vis = [[0] * cols for _ in range(rows)]
    cc = 0

    for i in range(rows):
        for j in range(cols):
            if img[i, j] == 0 and not vis[i][j]:
                chk = bfs(vis, img, (i, j))
                if chk[0] == 1:
                    cc += 1

    if cc == 0:
        # print("hi")
        hl = horlines(img)
        vl = verlines(img)
        return [hl, vl]

    return [10, 10]

# ---------------------------
# Main script
# ---------------------------
folder_path = input("Enter folder path: ").strip()

for filename in os.listdir(folder_path):
    if filename.lower().endswith((".jpg", ".png", ".jpeg")):
        file_path = os.path.join(folder_path, filename)
        img = cv2.imread(file_path)
        if img is None:
            print(f"❌ Failed to load {filename}")
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

        ans = ccs(binary)
        resultsh = []
        resultv = []
        filenames = []

        for filename in os.listdir(folder_path):
            if filename.lower().endswith((".jpg", ".png", ".jpeg", ".bmp", ".tif")):
                file_path = os.path.join(folder_path, filename)
                img = cv2.imread(file_path)

                if img is None:
                    print(f"❌ Failed to load {filename}")
                    continue

                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

                value = ccs(binary)   # call your function here
                resultsh.append(value[0])
                resultv.append(value[1])
                filenames.append(filename)

                # print(f"{filename}: {value}")

    # --- Plot results ---
    plt.figure(figsize=(12,6))
    plt.plot(resultv, marker='o', linestyle='-')
    plt.title("vertical lines for each image")
    plt.xlabel("Image index")
    plt.ylabel("Function output")
    plt.grid(True)
    plt.show()

