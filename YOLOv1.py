import torch
import torch.nn as nn
from utils import (
    intersection_over_union,
    non_max_suppression,
    mean_average_precision,
    cellboxes_to_boxes,
    get_bboxes,
    plot_image,
    save_checkpoint,
    load_checkpoint,
)
import pandas as pd
import os
from PIL import Image
import torchvision.transforms as transforms
import torch.optim as optim
from tqdm import tqdm
from torch.utils.data import DataLoader
from pathlib import Path

import os, csv

def create_csv(train_txt: str, test_txt: str, out_dir: str = "."):
    """
    Reads train.txt/test.txt (each line = path to an image).
    Writes train.csv/test.csv with header and two columns:
      image_file,label_file
    Returns absolute paths to the CSVs.
    """
    os.makedirs(out_dir, exist_ok=True)

    def _write(txt_path: str, csv_name: str):
        out_csv = os.path.join(out_dir, csv_name)
        with open(txt_path, "r") as fin, open(out_csv, "w", newline="") as fout:
            w = csv.writer(fout)
            # IMPORTANT: include header so pd.read_csv(csv_file) works w/o header=None
            w.writerow(["image_file", "label_file"])
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                img_fname = os.path.basename(line)                      # e.g. abc.jpg
                base, _ = os.path.splitext(img_fname)
                label_fname = base + ".txt"                             # e.g. abc.txt
                w.writerow([img_fname, label_fname])
        return os.path.abspath(out_csv)

    train_csv = _write(train_txt, "train.csv")
    test_csv  = _write(test_txt,  "test.csv")
    return train_csv, test_csv



architecture_config = [
    (7,64,2,3),     # size of kernel, output kernels, stride, padding (if 1x1 conv: padding = 0, for 3x3 : 1, for 7x7 : 3 ...)
    "M",            # maxpool
    (3,192,1,1),
    "M",
    (1,128,1,0),
    (3,256,1,1),
    (1,512,1,0),
    (3,1024,1,1),
    "M",
    [(1,512,1,0), (3,512,1,1), 4],
    (1,512,1,0), 
    (3,1024,1,1),
    "M",
    [(1,512,1,0), (3,1024,1,1), 2],
    (3,1024,1,1),
    (3,1024,2,1),
    (3,1024,1,1),
    (3,1024,1,1)
]

class CNNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, **kwargs):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, bias=False, **kwargs)
        self.batchnorm = nn.BatchNorm2d(out_channels)
        self.leakyrelu = nn.LeakyReLU(0.1)
    
    def forward(self, x):
        return self.leakyrelu(self.batchnorm(self.conv(x)))

class YOLOv1(nn.Module):
    def __init__(self, in_channels=3, **kwargs):
        super().__init__()
        self.architecture = architecture_config
        self.in_channels = in_channels
        self.darknet = self.create_conv_layers(self.architecture)
        self.fcs = self.create_fcs(**kwargs)

    def forward(self, x):
        x = self.darknet(x)
        return self.fcs(torch.flatten(x, start_dim=1))
    
    def create_conv_layers(self, architecture):
        layers = []
        in_channels = self.in_channels
        for x in architecture:
            if type(x)==tuple:
                layers+= [CNNBlock(in_channels, out_channels=x[1], kernel_size=x[0], stride=x[2], padding=x[3])]
                in_channels = x[1]
            elif type(x)==str: #"M"
                layers+= [nn.MaxPool2d(kernel_size=2, stride=2)]
            elif type(x)==list:
                conv1 = x[0]
                conv2 = x[1]
                num = x[2]
                for i in range(num):
                    layers+= [CNNBlock(in_channels, out_channels=conv1[1], kernel_size=conv1[0], stride=conv1[2], padding=conv1[3])]
                    layers+= [CNNBlock(conv1[1], out_channels=conv2[1], kernel_size=conv2[0], stride=conv2[2], padding=conv2[3])] 
                    in_channels = conv2[1]
        
        return nn.Sequential(*layers)
    
    def create_fcs(self, split_size, num_boxes, num_classes):
        S,B,C = split_size, num_boxes, num_classes
        return nn.Sequential(
            nn.Flatten(),
            nn.Linear(1024*S*S, 4096),
            nn.Dropout(0.0),
            nn.LeakyReLU(0.1),
            nn.Linear(4096, S*S*(C+5*B))
        )
    
class YoloLoss(nn.Module):
    def __init__(self, S=7, B=2, C=20):
        super().__init__()
        self.mse = nn.MSELoss(reduction = "sum")
        self.S = S
        self.B = B
        self.C = C
        self.lambda_noobj = 0.5
        self.lambda_coord = 5
    
    def forward(self, predictions, target):
    # [N, S, S, C+5B]
        predictions = predictions.reshape(-1, self.S, self.S, self.C + self.B * 5)

        # IoU of each predicted box with the (single) GT box in that cell
        iou_b1 = intersection_over_union(predictions[..., 21:25], target[..., 21:25])
        iou_b2 = intersection_over_union(predictions[..., 26:30], target[..., 21:25])
        ious = torch.stack([iou_b1, iou_b2], dim=0)  # [2, N, S, S]

        # best box per cell
        iou_maxes, bestbox = torch.max(ious, dim=0)  # bestbox ∈ {0,1}
        exists_box = target[..., 20].unsqueeze(-1)   # [N,S,S,1]

        # ---- Coordinate loss (only where an object exists) ----
        # pick the responsible box coords
        box_pred = bestbox.unsqueeze(-1) * predictions[..., 26:30] + (1 - bestbox).unsqueeze(-1) * predictions[..., 21:25]
        box_target = target[..., 21:25]

        # sqrt on w,h
        box_pred_xy = box_pred[..., 0:2]
        box_pred_wh = torch.sign(box_pred[..., 2:4]) * torch.sqrt(torch.abs(box_pred[..., 2:4] + 1e-6))
        box_tgt_xy = box_target[..., 0:2]
        box_tgt_wh = torch.sqrt(box_target[..., 2:4])

        box_pred = torch.cat([box_pred_xy, box_pred_wh], dim=-1)
        box_target = torch.cat([box_tgt_xy, box_tgt_wh], dim=-1)

        box_loss = self.mse(
            torch.flatten(exists_box * box_pred, end_dim=-2),
            torch.flatten(exists_box * box_target, end_dim=-2),
        )

        # ---- Objectness (confidence) loss ----
        # confidences for both boxes
        conf_b1 = predictions[..., 20:21]
        conf_b2 = predictions[..., 25:26]
        conf_pred = bestbox.unsqueeze(-1) * conf_b2 + (1 - bestbox).unsqueeze(-1) * conf_b1

        obj_loss = self.mse(
            torch.flatten(exists_box * conf_pred),
            torch.flatten(exists_box * target[..., 20:21]),  # target objectness is 1 where object exists
        )

        # ---- No-object loss (both boxes should be 0 where no object) ----
        noobj_mask = 1 - exists_box
        noobj_loss = self.mse(
            torch.flatten(noobj_mask * conf_b1),
            torch.flatten(noobj_mask * torch.zeros_like(conf_b1)),
        ) + self.mse(
            torch.flatten(noobj_mask * conf_b2),
            torch.flatten(noobj_mask * torch.zeros_like(conf_b2)),
        )

        # ---- Class loss (only where an object exists) ----
        class_loss = self.mse(
            torch.flatten(exists_box * predictions[..., :self.C], end_dim=-2),
            torch.flatten(exists_box * target[..., :self.C], end_dim=-2),
        )

        loss = self.lambda_coord * box_loss + obj_loss + self.lambda_noobj * noobj_loss + class_loss
        return loss

class DatasetYOLOv1(torch.utils.data.Dataset):
    def __init__(self, csv_file, img_dir, label_dir, S=7, B=2, C=20, transform=None):
        self.annotations = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.S = S
        self.B = B
        self.C = C

    def __len__(self):
        return len(self.annotations)
    
    def __getitem__(self, index):
        label_path = os.path.join(self.label_dir, self.annotations.iloc[index,1])
        boxes = []
        with open(label_path) as f:
            for label in f.readlines():
                class_label, x, y, w, h = [float(x) if float(x)!=int(float(x)) else int(x)
                                           for x in label.replace("\n", "").split()]
                boxes.append([class_label, x, y, h, w])
        img_path = os.path.join(self.img_dir, self.annotations.iloc[index,0])
        image = Image.open(img_path).convert("RGB")
        boxes = torch.tensor(boxes)

        if self.transform:
            image, boxes = self.transform(image, boxes)
        
        label_matrix = torch.zeros((self.S, self.S, self.C+5))
        for box in boxes:
            class_label, x, y, h, w = box.tolist()
            class_label = int(class_label)
            i, j = int(self.S*y), int(self.S*x)
            x_cell, y_cell = self.S*x-j, self.S*y-i
            w_cell, h_cell = w*self.S, h*self.S

            if label_matrix[i,j,20]==0:
                label_matrix[i,j,20] = 1
                box_coordinates = torch.tensor([x_cell, y_cell, w_cell, h_cell])
                label_matrix[i, j, 21:25] = box_coordinates
                label_matrix[i, j, class_label] = 1
        
        return image, label_matrix

seed = 123
torch.manual_seed(seed)     # so that every time same dataset is loaded

#hyperparameters
LEARNING_RATE = 2e-5
DEVICE = "cpu"
BATCH_SIZE = 16
WEIGHT_DECAY = 0
EPOCHS = 10
NUM_WORKERS = 0    # no of parallel processes
PIN_MEMORY = False   # only for GPU
LOAD_MODEL = False
LOAD_MODEL_FILE = "overfit.pth.tar"
IMG_DIR = "/Users/tanisha/Desktop/CNNs/demo/images/train"
LABEL_DIR = "/Users/tanisha/Desktop/CNNs/demo/labels/train"

class Compose(object):
    def __init__(self, transforms):
        self.transforms = transforms
    
    def __call__(self, img, bboxes):
        for t in self.transforms:
            img, bboxes = t(img), bboxes
        
        return img, bboxes

transform = Compose([transforms.Resize((448,448)), transforms.ToTensor()])

def train_fn(train_loader, model, optimiser, loss_fn):
    loop = tqdm(train_loader, leave=True)   #live progress tracking
    mean_loss = []      # tracks loss for each batch

    for batch_idx, (x,y) in enumerate(loop):
        x, y = x.to(DEVICE), y.to(DEVICE)       #x: images, y: real values
        out = model(x)                          #real output from model (predictions)
        loss = loss_fn(out, y)                  #compare real and prediction values and calculate loss
        mean_loss.append(loss.item())           
        optimiser.zero_grad()                   #return gradients to zero for next batch.
        loss.backward()                         #back propagation
        optimiser.step()                        #weights updated
        loop.set_postfix(loss = loss.item())
    
    print (f"Mean loss was {sum(mean_loss)/len(mean_loss)}")

def generate_split_txt(train_images_dir: str,
                       test_images_dir: str,
                       out_train_txt: str,
                       out_test_txt: str,
                       exts=(".jpg", ".jpeg", ".png")) -> tuple[str, str]:
    """
    Scans the given train/test image directories and writes two list files:
    - out_train_txt: absolute paths to train images (one per line)
    - out_test_txt:  absolute paths to test images (one per line)
    Returns the two txt paths.
    """
    def _write_list(img_dir: str, out_txt: str):
        os.makedirs(os.path.dirname(out_txt), exist_ok=True)
        with open(out_txt, "w") as f:
            for name in sorted(os.listdir(img_dir)):
                if name.lower().endswith(exts):
                    f.write(os.path.join(img_dir, name) + "\n")
        return os.path.abspath(out_txt)

    train_txt = _write_list(train_images_dir, out_train_txt)
    test_txt  = _write_list(test_images_dir,  out_test_txt)
    return train_txt, test_txt


'''
def main():
    model = YOLOv1(split_size=7, num_boxes=2, num_classes=20).to(DEVICE)
    optimiser = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    loss_fn = YoloLoss(S=7, B=2, C=20)
    
    train_dataset = DatasetYOLOv1(csv_file="/Users/tanisha/Downloads/100examples.csv", transform=transform, img_dir=IMG_DIR, label_dir=LABEL_DIR)
    test_dataset = DatasetYOLOv1()
    train_loader = DataLoader(
        dataset=train_dataset, 
        batch_size=BATCH_SIZE, 
        num_workers=NUM_WORKERS, 
        pin_memory=PIN_MEMORY, 
        shuffle=True, 
        drop_last=True
        )
    test_loader = DataLoader(
        dataset=test_dataset, 
        batch_size=BATCH_SIZE, 
        num_workers=NUM_WORKERS, 
        pin_memory=PIN_MEMORY, 
        shuffle=True, 
        drop_last=True
        )
    for epoch in range(EPOCHS):
        pred_boxes, target_boxes = get_bboxes(train_loader, model, iou_threshold=0.5, threshold=0.4)
        mean_avg_precision = mean_average_precision(pred_boxes, target_boxes, iou_threshold=0.5, box_format="midpoint")
        print(f"Train mAP : {mean_avg_precision}")
        train_fn(train_loader, model, optimiser, loss_fn)
'''

def main():
    # --- Paths you already have ---
    BASE = "/Users/tanisha/Desktop/CNNs/demo"
    IMG_DIR_TRAIN = os.path.join(BASE, "images", "train")
    IMG_DIR_TEST  = os.path.join(BASE, "images", "test")
    LABEL_DIR_TRAIN = os.path.join(BASE, "labels", "train")
    LABEL_DIR_TEST  = os.path.join(BASE, "labels", "test")

    # Your existing globals for train dataset already point to train dirs:
    # IMG_DIR  = IMG_DIR_TRAIN
    # LABEL_DIR = LABEL_DIR_TRAIN
    # (keep them as-is for backward compatibility)
    # If you prefer, you can also just set:
    # IMG_DIR = IMG_DIR_TRAIN
    # LABEL_DIR = LABEL_DIR_TRAIN

    # --- 1) Generate train.txt / test.txt from the directories ---
    TRAIN_TXT = os.path.join(BASE, "splits", "train.txt")
    TEST_TXT  = os.path.join(BASE, "splits", "test.txt")
    generate_split_txt(IMG_DIR_TRAIN, IMG_DIR_TEST, TRAIN_TXT, TEST_TXT)

    # --- 2) Create train.csv / test.csv from those txts (as your Dataset expects) ---
    CSV_DIR = os.path.join(BASE, "csv")
    train_csv, test_csv = create_csv(TRAIN_TXT, TEST_TXT, out_dir=CSV_DIR)

    # --- 3) Model / optim / loss (unchanged) ---
    model = YOLOv1(split_size=7, num_boxes=2, num_classes=20).to(DEVICE)
    optimiser = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    loss_fn = YoloLoss(S=7, B=2, C=20)

    def assert_head_shape(model, S=7, C=20, B=2):
        last = model.fcs[-1]
        expected = S * S * (C + 5 * B)
        got = getattr(last, "out_features", None)
        assert got == expected, f"Head out_features={got} != expected {expected} (S={S}, C={C}, B={B})"
    assert_head_shape(model, S=7, C=20, B=2)

    # # (optional: dummy forward check)
    # with torch.no_grad():
    #     dummy = torch.randn(2, 3, 448, 448)
    #     out = model(dummy)
    #     print("Model raw output:", tuple(out.shape))  # expect (2, 1470)

    # --- 4) Datasets (DatasetYOLOv1 stays exactly as you wrote it) ---
    train_dataset = DatasetYOLOv1(
        csv_file=train_csv,
        img_dir=IMG_DIR_TRAIN,      # train images directory
        label_dir=LABEL_DIR_TRAIN,  # train labels directory
        S=7, B=2, C=20,
        transform=None
    )
    test_dataset = DatasetYOLOv1(
        csv_file=test_csv,
        img_dir=IMG_DIR_TEST,       # test images directory
        label_dir=LABEL_DIR_TEST,   # test labels directory
        S=7, B=2, C=20,
        transform=None
    )
    # ✅ Set transform attributes BEFORE any indexing or sanity checks
    for ds in (train_dataset, test_dataset):
        ds.transform = transform   # correct spelling
        ds.trasform  = transform   # to satisfy the typo in __getitem__

    # run this after you build train_dataset
    idx = 0  # pick a sample index that you know has that label
    image, y = train_dataset[idx]   # y is [S,S,C+5] = [7,7,25]
    S = train_dataset.S

    # find the cell with objectness=1
    cells = (y[..., 20] == 1).nonzero(as_tuple=False)
    print("Positive cells:", cells.tolist())

    if len(cells) > 0:
        i, j = cells[0].tolist()
        cls_hot = y[i, j, :20].argmax().item()
        x_cell, y_cell, w_cell, h_cell = y[i, j, 21:25].tolist()
        # recover normalized coords
        x = (j + x_cell) / S
        y_norm = (i + y_cell) / S
        w = w_cell / S
        h = h_cell / S
        print(f"class={cls_hot}, x={x:.4f}, y={y_norm:.4f}, w={w:.4f}, h={h:.4f}")

    
    # ✅ Debug mode: overfit 1 image
    # train_dataset.annotations = train_dataset.annotations.iloc[:1].reset_index(drop=True)
    # BATCH_SIZE = 1
    # EPOCHS = 10
    # NUM_WORKERS = 0


    # --- 5) Dataloaders (unchanged) ---
    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        shuffle=True,
        drop_last=False 
    )
    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        shuffle=False,
        drop_last=False
    )

    # --- 6) Train/eval loop (unchanged) ---
    EVAL_EVERY = 5       # compute mAP every 5 epochs
    MAX_EVAL_BATCHES = 4 # only evaluate a few batches

    for epoch in range(EPOCHS):
        if epoch % EVAL_EVERY == 0:
            pred_boxes, target_boxes = get_bboxes(
                train_loader, model,
                iou_threshold=0.5,
                threshold=0.05,            # low early on
            )
            # optional: downsample eval
            pred_boxes = pred_boxes[:500]
            target_boxes = target_boxes[:500]

            mAP = mean_average_precision(pred_boxes, target_boxes, 0.5, "midpoint")
            print(f"[epoch {epoch}] mAP: {mAP:.4f}")

        train_fn(train_loader, model, optimiser, loss_fn)


if __name__== "__main__":
    main()

