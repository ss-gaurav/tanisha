import torch
import torch.nn as nn
import pandas as pd
import os
import glob
from PIL import Image
import torchvision.transforms as transforms
import torch.optim as optim
from tqdm import tqdm
from torch.utils.data import DataLoader
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from utils_self import (intersection_over_union, generate_csvs, assert_head_shape, train_fn, get_bboxes, mean_average_precision, _box_iou_xyxy, _nms_xyxy)

#cnn : tuple - (input kers, output kers, stride, ker_size, padding), maxpool - "M", list - [(tuple), no of repetitions]
cnn_architecture = [
    (3,64,2,7,3),
    "M",
    (64,192,1,3,1),
    "M",
    (192,128,1,1,0), (128,256,1,3,1), (256,256,1,1,0), (256,512,1,3,1),
    "M",
    [(512,256,1,1,0), (256,512,1,3,1), 4], (512,512,1,1,0), (512,1024,1,3,1),
    "M",
    [(1024,512,1,1,0),(512,1024,1,3,1), 2], (1024,1024,1,3,1),
    "M",
    (1024,1024,1,3,1), (1024,1024,1,3,1)
]

class cnn_block(nn.Module):
    def __init__(self, in_channels, out_channels, **kwargs):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, bias=False, **kwargs)      #bias = False because batchnorm already has a bias, thus making it redundant
        self.batchnorm = nn.BatchNorm2d(out_channels)
        self.relu = nn.LeakyReLU(0.1)       #instead of the actual ReLU function, if x<0, this outputs 0.1x instead of 0.

    def forward(self, x):
        return self.relu(self.batchnorm(self.conv(x)))

class YOLO_model(nn.Module):
    def __init__(self, split_size=7, num_boxes=2, num_classes=20, in_channels=3):
        super().__init__()
        self.S, self.B, self.C = split_size, num_boxes, num_classes
        self.in_channels = in_channels
        self.architecture = cnn_architecture
        self.darknet = self.create_conv_layers()

        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, 448, 448)
            feat = self.darknet(dummy)                 # [1, C', H', W']
            self._in_features = feat.numel() // feat.shape[0]  # C' * H' * W'

        self.fcs = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self._in_features, 4096),        # <-- uses probed size
            nn.LeakyReLU(0.1),
            nn.Linear(4096, self.S*self.S*(self.C+5*self.B))
        )

    
    def forward(self, x):
        x = self.darknet(x)
        x = torch.flatten(x, start_dim=1)
        return self.fcs(x)
    
    def create_conv_layers(self):
        layers = []
        in_channels = self.in_channels
        for layer in cnn_architecture:
            if (type(layer)==tuple):
                layers.append(cnn_block(in_channels=layer[0], out_channels=layer[1], stride=layer[2], kernel_size=layer[3], padding=layer[4]))
            elif (type(layer)==list):
                c1, c2, n = layer[0], layer[1], layer[2]
                for i in range(n):
                    layers.append(cnn_block(in_channels=c1[0], out_channels=c1[1], stride=c1[2], kernel_size=c1[3], padding=c1[4]))
                    layers.append(cnn_block(in_channels=c2[0], out_channels=c2[1], stride=c2[2], kernel_size=c2[3], padding=c2[4]))
            else:
                layers.append(nn.MaxPool2d(stride=2, kernel_size=2))
        return nn.Sequential(*layers)

    def create_fcs(self, in_channels, S, B, C):
        return nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_channels*S*S, 4096),
            nn.LeakyReLU(0.1),
            nn.Linear(4096, S*S*(5*B+C))
        )

class YOLO_loss(nn.Module):
    def __init__(self, S, B, C):
        super().__init__()
        self.S = S
        self.B = B
        self.C = C
        self.mse = nn.MSELoss(reduction="sum")
        self.lambda_noobj = 0.5
        self.lambda_coord = 5

    def forward(self, predictions, target):
        # going forward with loss, we basically have a set of predictions and targets. 
    #     the predictions are stored in the format: classes (0-20), bb1(21-25), bb2(26-30) where at 25 and 30 the objectness scores are put.
    #     the target is stored in the format: classes (0-20), bb(21-25). here we have only 1 bounding box cuz no predictions.objectness:0/1
    #     going forward, we have to calculate the ious of the two bounding boxes with the target box and then we have to calculate the loss (regression)
    #     the flow is as follows:

    #         reshape predictions (to Nx7x7x30) because rn predictions is a flattened vector
    #         now for each grid cell find ious with corresponding targets using tensor operations and stack them. Nx7x7x30 --> Nx7x7x2
    #         now find the best box using max iou. this will be 7x7x1 vector, where bestbox=0 means 1st box and bestbox=1 means 2nd box.
    #         also find the 7x7 vector of 0s and 1s using target objectness to find which cells contain the object centers.
    #         and find the best boxes for prediction. (under a new tensor. now both target and pred are 7x7x1)
    #         also calculate regression loss as mse(pred,target).

    #         now, we can calculate the coordinate losses:
    #             mse(sqrt(h_p)-sqrt(h_t)) same for width
    #             mse(x_p-x_t) same for y
            
    #         then, we can calculate the object loss using confidences:
    #             conf(box1) = preds(...,20:21)
    #             conf(box2) = preds(...,25:26)
    #             using bestbox for the cell, find the confidence scores for each grid cell
    #             mse(confidence score * exists box, targets(..., 20:21) * exists box) = object loss
            
    #         after this, we calculate the class loss, which is calculated only for boxes with a class:
    #             so class loss = mse(exists_box * (preds(...,0:20)-targets(...,0:20))
            
    #         finally, we calculate the no object loss:
    #             no object mask = 1-exists box (1 if no obj, 0 if object present)
    #             no object confidence for each box:
    #                 no_obj loss = mse(no_obj_mask * (conf_box1, zeros) + mse(no_obj_mask * (conf_box2, zeros)
            
    #         so total loss becomes:
    #             losss = addition of all 4 with lambdas
    #             return this loss in forward pass.       # loss is single number

        '''
        Assumes:
        C = 20, B = 2, S = 7
        predictions: (N, S*S*(20+5*2))  # flat from your FC head
        target:      (N, S, S, 25) or flat (N, S*S*25)
        Layout per cell (pred):
        0:20 = class logits
        20:24 = box1 xywh, 24:25 = box1 conf
        25:29 = box2 xywh, 29:30 = box2 conf
        Layout per cell (target):
        0:20 = class one-hot, 20:21 = obj flag (0/1), 21:25 = gt xywh (cell-relative)
        '''
        N = predictions.shape[0]
        Dp = self.C + 5*self.B  # 30
        Dt = self.C + 5         # 25

    # --- reshape to NHWC for both tensors (keeps your original indexing style) ---
        if predictions.dim() == 2 and predictions.shape[1] == self.S*self.S*Dp:
            predictions = predictions.view(N, self.S, self.S, Dp)
        elif predictions.dim() == 4 and predictions.shape[-1] == Dp:
            pass
        elif predictions.dim() == 4 and predictions.shape[1] == Dp:
            predictions = predictions.permute(0, 2, 3, 1).contiguous()
        else:
            raise RuntimeError(f"Unexpected predictions shape {tuple(predictions.shape)}")

        if target.dim() == 2 and target.shape[1] == self.S*self.S*Dt:
            target = target.view(N, self.S, self.S, Dt)
        elif target.dim() == 4 and target.shape[-1] == Dt:
            pass
        elif target.dim() == 4 and target.shape[1] == Dt:
            target = target.permute(0, 2, 3, 1).contiguous()
        else:
            raise RuntimeError(f"Unexpected target shape {tuple(target.shape)}")

    # --- slices (C=20,B=2) ---
    # predictions
        pred_cls = predictions[..., :self.C]        # (N,S,S,20)
        b1_xywh  = predictions[..., 20:24]          # (N,S,S,4)
        b1_conf  = predictions[..., 24:25]          # (N,S,S,1)
        b2_xywh  = predictions[..., 25:29]          # (N,S,S,4)
        b2_conf  = predictions[..., 29:30]          # (N,S,S,1)

    # targets
        exists_box = target[..., 20:21]             # (N,S,S,1) in {0,1}
        gt_xywh    = target[..., 21:25]             # (N,S,S,4)
        tgt_cls    = target[..., :self.C]           # (N,S,S,20)

        # --- IoU to choose responsible box (expects midpoint xywh) ---
        iou_b1 = intersection_over_union(b1_xywh, gt_xywh)  # (N,S,S) or (N,S,S,1)
        iou_b2 = intersection_over_union(b2_xywh, gt_xywh)

        # squeeze trailing 1 if IoU returns (N,S,S,1)
        if iou_b1.dim() == 4 and iou_b1.size(-1) == 1: iou_b1 = iou_b1.squeeze(-1)
        if iou_b2.dim() == 4 and iou_b2.size(-1) == 1: iou_b2 = iou_b2.squeeze(-1)

        ious = torch.stack([iou_b1, iou_b2], dim=0)        # (2,N,S,S)
        _, bestbox = torch.max(ious, dim=0)                # (N,S,S) values 0 or 1
        bestbox = bestbox.unsqueeze(-1).to(predictions)    # (N,S,S,1) for broadcast

        # --- select responsible predictions for coords & conf ---
        box_pred  = bestbox * b2_xywh + (1 - bestbox) * b1_xywh      # (N,S,S,4)
        conf_pred = bestbox * b2_conf + (1 - bestbox) * b1_conf      # (N,S,S,1)

    # --- YOLOv1 sqrt on w,h (both pred & target) ---
        eps = 1e-6
        box_pred_xy = box_pred[..., 0:2]
        box_pred_wh = torch.sign(box_pred[..., 2:4]) * torch.sqrt(torch.clamp(box_pred[..., 2:4].abs(), min=eps))
        box_tgt_xy  = gt_xywh[..., 0:2]
        box_tgt_wh  = torch.sqrt(torch.clamp(gt_xywh[..., 2:4], min=eps))

        box_pred_t  = torch.cat([box_pred_xy, box_pred_wh], dim=-1)
        box_tgt_t   = torch.cat([box_tgt_xy,  box_tgt_wh],  dim=-1)

    # --- losses (keep your original structure) ---
    # 1) coordinate loss (only where object exists)
        box_loss = self.mse(
            torch.flatten(exists_box * box_pred_t, end_dim=-2),
            torch.flatten(exists_box * box_tgt_t,  end_dim=-2),
        )

        # 2) objectness loss (target conf = 1 where object exists)
        obj_loss = self.mse(
            torch.flatten(exists_box * conf_pred),
            torch.flatten(exists_box * torch.ones_like(conf_pred)),
        )

    # 3) no-object loss on both boxes
        noobj = 1.0 - exists_box
        noobj_loss = self.mse(torch.flatten(noobj * b1_conf), torch.flatten(noobj * 0.0)) + \
                    self.mse(torch.flatten(noobj * b2_conf), torch.flatten(noobj * 0.0))

        # 4) class loss (only where object exists)
        class_loss = self.mse(
            torch.flatten(exists_box * pred_cls, end_dim=-2),
            torch.flatten(exists_box * tgt_cls,  end_dim=-2),
        )

        loss = self.lambda_coord * box_loss + obj_loss + self.lambda_noobj * noobj_loss + class_loss
        return loss

    # def forward(self, predictions, target):  
    #     cell = predictions[0, 0, 0]  # one cell, shape (30,)
    #     print("cls 0:20 mean", cell[0:20].mean().item())
    #     print("b1 xywh 20:24", cell[20:24])
    #     print("b1 conf 24:25", cell[24:25])
    #     print("b2 xywh 25:29", cell[25:29])
    #     print("b2 conf 29:30", cell[29:30])    
    #     '''
    #     going forward with loss, we basically have a set of predictions and targets. 
    #     the predictions are stored in the format: classes (0-20), bb1(21-25), bb2(26-30) where at 25 and 30 the objectness scores are put.
    #     the target is stored in the format: classes (0-20), bb(21-25). here we have only 1 bounding box cuz no predictions.objectness:0/1
    #     going forward, we have to calculate the ious of the two bounding boxes with the target box and then we have to calculate the loss (regression)
    #     the flow is as follows:

    #         reshape predictions (to Nx7x7x30) because rn predictions is a flattened vector
    #         now for each grid cell find ious with corresponding targets using tensor operations and stack them. Nx7x7x30 --> Nx7x7x2
    #         now find the best box using max iou. this will be 7x7x1 vector, where bestbox=0 means 1st box and bestbox=1 means 2nd box.
    #         also find the 7x7 vector of 0s and 1s using target objectness to find which cells contain the object centers.
    #         and find the best boxes for prediction. (under a new tensor. now both target and pred are 7x7x1)
    #         also calculate regression loss as mse(pred,target).

    #         now, we can calculate the coordinate losses:
    #             mse(sqrt(h_p)-sqrt(h_t)) same for width
    #             mse(x_p-x_t) same for y
            
    #         then, we can calculate the object loss using confidences:
    #             conf(box1) = preds(...,20:21)
    #             conf(box2) = preds(...,25:26)
    #             using bestbox for the cell, find the confidence scores for each grid cell
    #             mse(confidence score * exists box, targets(..., 20:21) * exists box) = object loss
            
    #         after this, we calculate the class loss, which is calculated only for boxes with a class:
    #             so class loss = mse(exists_box * (preds(...,0:20)-targets(...,0:20))
            
    #         finally, we calculate the no object loss:
    #             no object mask = 1-exists box (1 if no obj, 0 if object present)
    #             no object confidence for each box:
    #                 no_obj loss = mse(no_obj_mask * (conf_box1, zeros) + mse(no_obj_mask * (conf_box2, zeros)
            
    #         so total loss becomes:
    #             losss = addition of all 4 with lambdas
    #             return this loss in forward pass.       # loss is single number

    #     '''
    #     predictions = predictions.reshape(-1, self.S, self.S, self.C + self.B * 5)
    #     b1_xywh  = predictions[..., 20:24]
    #     b1_conf  = predictions[..., 24:25]
    #     b2_xywh  = predictions[..., 25:29]
    #     b2_conf  = predictions[..., 29:30]

    #     gt_xywh  = target[..., 21:25]          # ground-truth xywh (cell-relative)
    #     exists_box = target[..., 20:21]
    #     iou_b1 = intersection_over_union(b1_xywh, gt_xywh)   # (N,S,S,1) or (N,S,S)
    #     iou_b2 = intersection_over_union(b2_xywh, gt_xywh)
    #     ious = torch.stack([iou_b1, iou_b2], dim=0)

    #     iou_maxes, bestbox = torch.max(ious, dim=0)  
    #     exists_box = target[..., 20].unsqueeze(-1)   
    #     iou_maxes, bestbox = torch.max(ious, dim=0)          # bestbox in {0,1}, shape (N,S,S,1) or (N,S,S)
    #     if bestbox.dim() == 3:
    #         bestbox = bestbox.unsqueeze(-1)                  # ensure (N,S,S,1)

    #     # select responsible box coords & conf
    #     box_pred  = bestbox * b2_xywh + (1 - bestbox) * b1_xywh
    #     conf_pred = bestbox * b2_conf + (1 - bestbox) * b1_conf

    #     # width/height sqrt transform (stable)
    #     eps = 1e-6
    #     box_pred_xy = box_pred[..., 0:2]
    #     box_pred_wh = torch.sign(box_pred[..., 2:4]) * torch.sqrt(torch.clamp(box_pred[..., 2:4].abs(), min=eps))
    #     box_tgt_xy  = gt_xywh[..., 0:2]
    #     box_tgt_wh  = torch.sqrt(torch.clamp(gt_xywh[..., 2:4], min=eps))


    #     box_pred = torch.cat([box_pred_xy, box_pred_wh], dim=-1)
    #     box_target = torch.cat([box_tgt_xy, box_tgt_wh], dim=-1)

    #     box_loss = self.mse(
    #         torch.flatten(exists_box * box_pred, end_dim=-2),
    #         torch.flatten(exists_box * box_target, end_dim=-2),
    #     )

    #     conf_b1 = predictions[..., 20:21]
    #     conf_b2 = predictions[..., 25:26]
    #     conf_pred = bestbox.unsqueeze(-1) * conf_b2 + (1 - bestbox).unsqueeze(-1) * conf_b1

    #     # obj_loss = self.mse(
    #     #     torch.flatten(exists_box * conf_pred),
    #     #     torch.flatten(exists_box * target[..., 20:21]), 
    #     # )
    #     obj_loss = self.mse(
    #         torch.flatten(exists_box * conf_pred),
    #         torch.flatten(exists_box * torch.ones_like(conf_pred)),
    #     )

    #     # noobj_mask = 1 - exists_box
    #     # noobj_loss = self.mse(
    #     #     torch.flatten(noobj_mask * conf_b1),
    #     #     torch.flatten(noobj_mask * torch.zeros_like(conf_b1)),
    #     # ) + self.mse(
    #     #     torch.flatten(noobj_mask * conf_b2),
    #     #     torch.flatten(noobj_mask * torch.zeros_like(conf_b2)),
    #     # )
    #     noobj = 1.0 - exists_box
    #     noobj_loss = self.mse(torch.flatten(noobj * b1_conf), torch.flatten(noobj * 0.0)) + \
    #                 self.mse(torch.flatten(noobj * b2_conf), torch.flatten(noobj * 0.0))

    #     class_loss = self.mse(
    #             torch.flatten(exists_box * predictions[..., :self.C], end_dim=-2),
    #             torch.flatten(exists_box * target[..., :self.C], end_dim=-2),
    #         )

    #     loss = self.lambda_coord * box_loss + obj_loss + self.lambda_noobj * noobj_loss + class_loss
    #     return loss
    
class YOLO_Dataset(torch.utils.data.Dataset):
    # very importantly: x,y in image labels are between 0,1 (normalised)
    def __init__(self, csv_file, img_dir, label_dir, S=7, B=2, C=20, transform=None):
        '''
        csv_file : train/test : 
            contains a list of all images and their corresponding label files.
            format (img.png, label.txt)/(img_path, label_path)
            used to make mapping between images and labels.
        
        img_dir (label_dir): train/test :
            contains the folder which contains all the images(labels) (test/train depending on input)
        
        transform: used to pre-process images

        '''
        self.transform = transform
        self.annotations = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.S = S
        self.B = B
        self.C = C

    def __len__(self):
        return len(self.annotations)
        
    def __getitem__(self,index):
        '''
        for a particular image, this returns the image (HxWx3) and the label matrix (SxSx(C+5B)). steps are as follows:
            find the label_path using os.path.join
            initialise a new array "boxes" which stores the labels
            open label file using "with open(label_path) as f:"
                read each line of label file using "for label in f.readlines():"
                    split each line as [class label, x, y, h, w] where class label is int rest are float
                    append each of these in "boxes"
            find image using os.path.join and convert it to rgb
            convert "boxes" to pytorch tensor for easy calculations.
            transform the images and boxes if transform!=None
        '''
        label_path =  os.path.join(self.label_dir, self.annotations.iloc[index, 1])
        boxes = []
        
        with open(label_path) as f:
            for label in f.readlines():
                class_label, x, y, h, w = map(float, label.strip().split())
                class_label = int(class_label)
                boxes.append([class_label, x, y, h, w])
        image_path = os.path.join(self.img_dir, self.annotations.iloc[index,0])
        image = Image.open(image_path).convert("RGB")

        if (self.transform):
            image, boxes = self.transform(image, boxes)

        '''
        initialise a label matrix with sixe (SxSx(C+5B)) with zeros
        for each box in boxes:
            first convert box to python list and assign each value to class, x, y, h, w
            now, let us find which grid cell this object center belongs to:
                find Sx and Sy which is a value between (0,S)
                now convert Sx and Sy to integers. 
                int(Sx),int(Sy) gives the grid cell where object center is present. : name : x_grid, y_grid
            we also gotta find the x and y coordinates of the box wrt the grid cell:
                x_cell = Sx-(int(Sx)), y_cell = Sy-(int(Sy))
            we will also find w_cell and h_cell which will be height and width in grid cell units:
                w_cell = Sw, h_cell = Sh (basically, if w_cell=2 this means that width is twice the width of the grid cell)
            
            now check if objectness of this grid cell is zero, since only one object can be assigned per grid cell.
            if (label_matrix[x_grid, y_grid, 20]==0): 
                mark the objectness as 1
                mark the bounding box coordinates as x_cell,..., h_cell in label_matrix
                mark the corresponsing class as 1 and rest as 0. ([i,j, class_label])

        return image, label_matrix
        '''
        label_matrix = torch.zeros(self.S, self.S, self.C + 5)
        for box in boxes:
            class_label, x, y, h, w = box
            class_label = int(class_label)
            x_grid, y_grid = int(self.S * x), int(self.S * y)
            x_cell, y_cell = self.S * x - x_grid, self.S * y - y_grid
            h_cell, w_cell = h,w

            if (label_matrix[x_grid, y_grid, 20]==0):
                label_matrix[x_grid,y_grid,20]=1
                label_matrix[x_grid,y_grid, 21:25] = torch.tensor([x_cell,y_cell,h_cell,w_cell])
                label_matrix[x_grid,y_grid,class_label] = 1
        
        return image, label_matrix
    
class Compose(object):
    def __init__(self, transforms):
        self.transforms = transforms
    
    def __call__(self, img, bboxes):
        for t in self.transforms:
            img, bboxes = t(img), bboxes
        return img, bboxes

#initialise compose object : first t resizes image to 448x448 and second transforms it to a tensor.
transform = Compose([transforms.Resize((448,448)), transforms.ToTensor()]) 

seed = 123
torch.manual_seed(seed)

class InferenceEngine:
    """
    Minimal YOLOv1-style inference:
      - preprocess exactly like training (Resize 448, totensor)
      - forward() on your trained model
      - decode SxSx(20+5*2) -> absolute boxes
      - per-class NMS
      - optional visualization
    """
    def __init__(self, S=7, B=2, C=20, device="cpu", class_names=None):
        self.S, self.B, self.C = S, B, C
        self.device = device
        self.class_names = class_names
        self.tfm = transforms.Compose([transforms.Resize((448, 448)), transforms.ToTensor()])
        self.model = None

    @torch.no_grad()
    def load(self, weights_path, in_channels=3):
        self.model = YOLO_model(split_size=self.S, num_boxes=self.B, num_classes=self.C, in_channels=in_channels)
        self.model.to(self.device).eval()
        if weights_path and os.path.isfile(weights_path):
            ckpt = torch.load(weights_path, map_location=self.device)
            state = ckpt.get("state_dict", ckpt)
            try:
                self.model.load_state_dict(state, strict=True)
            except Exception:
                self.model.load_state_dict(state, strict=False)
            print(f"[InferenceEngine] loaded weights: {weights_path}")
        else:
            print(f"[InferenceEngine][WARN] weights not found: {weights_path} (random init)")

    @torch.no_grad()
    def _decode(self, pred_cell, img_w, img_h, conf_thresh=0.25, iou_thresh=0.45):
        """pred_cell: (S,S,D) with D=C+5B. Returns list[{'cls','score','xyxy'}]."""
        S, B, C = self.S, self.B, self.C
        D = C + 5 * B

        # normalize to (S,S,D)
        if pred_cell.dim() == 1:
            pred = pred_cell.view(S, S, D)
        elif pred_cell.dim() == 3 and pred_cell.shape[0] == D:
            pred = pred_cell.permute(1, 2, 0).contiguous()
        else:
            pred = pred_cell

        cls_logits = pred[..., :C]
        b1_xywh    = pred[..., C:C+4].clamp(0, 1)
        b1_conf    = pred[..., C+4:C+5].clamp(0, 1)
        b2_xywh    = pred[..., C+5:C+9].clamp(0, 1)
        b2_conf    = pred[..., C+9:C+10].clamp(0, 1)

        cls_prob = torch.softmax(cls_logits, dim=-1)

        dets = []
        for i in range(S):
            for j in range(S):
                cprob, cls_idx = torch.max(cls_prob[i, j], dim=-1)
                cprob  = float(cprob.item())
                cls_id = int(cls_idx.item())

                for xywh, conf in [(b1_xywh[i, j], b1_conf[i, j, 0]),
                                (b2_xywh[i, j], b2_conf[i, j, 0])]:
                    score = float(conf.item()) * cprob
                    if score < conf_thresh:
                        continue
                    cx_cell, cy_cell, w, h = [float(v) for v in xywh]
                    cx = (j + cx_cell) / S
                    cy = (i + cy_cell) / S
                    x1 = (cx - w/2) * img_w
                    y1 = (cy - h/2) * img_h
                    x2 = (cx + w/2) * img_w
                    y2 = (cy + h/2) * img_h
                    dets.append({"cls": cls_id, "score": score, "xyxy": (x1, y1, x2, y2)})

        # if no candidates, return empty list (never None)
        if not dets:
            return []

        # -------- per-class NMS --------
        final = []
        by_cls = {}
        for d in dets:
            by_cls.setdefault(d["cls"], []).append(d)

        for c_id, items in by_cls.items():
            boxes  = torch.tensor([it["xyxy"] for it in items], dtype=torch.float32)
            scores = torch.tensor([it["score"] for it in items], dtype=torch.float32)
            keep   = _nms_xyxy(boxes, scores, iou_thr=iou_thresh)  # imported from utils_self
            for k in keep:
                final.append(items[k])

        final.sort(key=lambda x: x["score"], reverse=True)
        return final

        
    def _draw_grid(self, img_draw, W, H):
        # draw SxS green grid
        for c in range(1, self.S):
            x = c * W / self.S
            img_draw.line([(x, 0), (x, H)], fill=(0, 255, 0), width=1)
        for r in range(1, self.S):
            y = r * H / self.S
            img_draw.line([(0, y), (W, y)], fill=(0, 255, 0), width=1)

    def _cell_boxes_abs(self, pred_cell, W, H):
        """Return raw per-cell b1/b2 boxes (xyxy, conf, cls_id, which_box)."""
        S, C = self.S, self.C
        b1_xywh = pred_cell[..., C:C+4].clamp(0, 1)
        b1_conf = pred_cell[..., C+4:C+5].clamp(0, 1)
        b2_xywh = pred_cell[..., C+5:C+9].clamp(0, 1)
        b2_conf = pred_cell[..., C+9:C+10].clamp(0, 1)
        cls_prob = torch.softmax(pred_cell[..., :C], dim=-1)
        cls_id = cls_prob.argmax(dim=-1)
        out = []
        for i in range(S):
            for j in range(S):
                for k, (xywh, conf) in enumerate([(b1_xywh[i,j], b1_conf[i,j,0]),
                                                  (b2_xywh[i,j], b2_conf[i,j,0])]):
                    cx_cell, cy_cell, w, h = [float(v) for v in xywh]
                    cx, cy = (j + cx_cell)/S, (i + cy_cell)/S
                    x1, y1 = (cx - w/2)*W, (cy - h/2)*H
                    x2, y2 = (cx + w/2)*W, (cy + h/2)*H
                    out.append(((x1,y1,x2,y2), float(conf.item()),
                                int(cls_id[i,j].item()), k+1))
        return out

    def _draw_boxes(self, draw, boxes, color=(255,0,0), label_fn=None):
        """Generic box drawer for dicts or (xyxy,label)."""
        try: font = ImageFont.truetype("arial.ttf", 14)
        except Exception: font = None
        for b in boxes:
            if isinstance(b, dict):
                x1,y1,x2,y2 = b["xyxy"]
                label = label_fn(b) if label_fn else None
            else:
                (x1,y1,x2,y2), label = b, None
            draw.rectangle([x1,y1,x2,y2], outline=color, width=2)
            if label:
                draw.text((x1, max(0, y1-12)), label, fill=color, font=font)


        # per-class NMS
        final = []
        by_cls = {}
        for d in dets:
            by_cls.setdefault(d["cls"], []).append(d)
        for c, items in by_cls.items():
            boxes = torch.tensor([it["xyxy"] for it in items], dtype=torch.float32)
            scores = torch.tensor([it["score"] for it in items], dtype=torch.float32)
            keep = _nms_xyxy(boxes, scores, iou_thr=iou_thresh)
            final += [items[k] for k in keep]
        final.sort(key=lambda x: x["score"], reverse=True)
        return final

    @torch.no_grad()
    def infer_image(self, image_path,
                conf=0.25,
                iou=0.45,
                save_path=None,
                viz_grid=False,
                viz_cells=False,
                save_grid_path=None):
        """
        Runs inference on a single image with optional visualization overlays.
        - save_path: final predictions (post-NMS)
        - viz_grid=True: overlays SxS grid
        - viz_cells=True: draws raw per-cell b1/b2 boxes
        - save_grid_path: path to save grid/cell visualization (optional)
        """
        assert self.model is not None, "Call load(weights) first or assign a trained model."

        img = Image.open(image_path).convert("RGB")
        W, H = img.size

        # preprocess like training
        x = self.tfm(img).unsqueeze(0).to(self.device)

        # forward pass
        out = self.model(x)
        D = self.C + 5 * self.B
        pred = out.view(1, self.S, self.S, D)[0].cpu()

        # decode predictions
        dets = self._decode(pred, img_w=W, img_h=H,
                            conf_thresh=conf, iou_thresh=iou)

        # -------------- Optional Grid / Cell Visualization --------------
        if viz_grid or viz_cells:
            grid_img = img.copy()
            draw_g = ImageDraw.Draw(grid_img)

            if viz_grid:
                # draw the grid
                for c in range(1, self.S):
                    x = c * W / self.S
                    draw_g.line([(x, 0), (x, H)], fill=(0, 255, 0), width=1)
                for r in range(1, self.S):
                    y = r * H / self.S
                    draw_g.line([(0, y), (W, y)], fill=(0, 255, 0), width=1)

            if viz_cells:
                # draw raw b1/b2 boxes
                b1_xywh = pred[..., self.C:self.C+4].clamp(0, 1)
                b1_conf = pred[..., self.C+4:self.C+5].clamp(0, 1)
                b2_xywh = pred[..., self.C+5:self.C+9].clamp(0, 1)
                b2_conf = pred[..., self.C+9:self.C+10].clamp(0, 1)
                for i in range(self.S):
                    for j in range(self.S):
                        for k, (xywh, conf) in enumerate([(b1_xywh[i, j], b1_conf[i, j, 0]),
                                                        (b2_xywh[i, j], b2_conf[i, j, 0])]):
                            cx_cell, cy_cell, w, h = [float(v) for v in xywh]
                            cx, cy = (j + cx_cell) / self.S, (i + cy_cell) / self.S
                            x1, y1 = (cx - w/2) * W, (cy - h/2) * H
                            x2, y2 = (cx + w/2) * W, (cy + h/2) * H
                            color = (50,150,255) if k == 0 else (255,150,50)
                            draw_g.rectangle([x1, y1, x2, y2], outline=color, width=1)
            if save_grid_path:
                grid_img.save(save_grid_path)

        # -------------- Final Prediction Visualization --------------
        if save_path:
            vis = img.copy()
            draw = ImageDraw.Draw(vis)
            try:
                font = ImageFont.truetype("arial.ttf", 14)
            except Exception:
                font = None

            for d in dets:
                x1, y1, x2, y2 = d["xyxy"]
                draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=2)
                cls_name = self.class_names[d["cls"]] if self.class_names else str(d["cls"])
                label = f"{cls_name}:{d['score']:.2f}"
                draw.text((x1, max(0, y1 - 12)), label, fill=(255, 0, 0), font=font)
            vis.save(save_path)

        return dets

    @torch.no_grad()
    def infer_folder(self, folder,
                    conf=0.25,
                    iou=0.45,
                    out_dir=None,
                    viz_grid=False,
                    viz_cells=False,
                    pred_suffix="_pred",
                    grid_suffix="_grid"):
        """
        Runs inference over all images in a folder.
        Saves visualizations if out_dir is provided:
        - <name>{pred_suffix}.png : final predictions (post-NMS)
        - <name>{grid_suffix}.png : grid + raw per-cell b1/b2 (if viz_* True)
        Returns: dict[path] -> detections (list of dicts)
        """
        assert self.model is not None, "Call load(weights) first"
        exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
        paths = [p for e in exts for p in glob.glob(os.path.join(folder, e))]
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        results = {}
        for p in paths:
            base = os.path.splitext(os.path.basename(p))[0]
            save_pred = os.path.join(out_dir, f"{base}{pred_suffix}.png") if out_dir else None
            save_grid = (
                os.path.join(out_dir, f"{base}{grid_suffix}.png")
                if (out_dir and (viz_grid or viz_cells))
                else None
            )

            dets = self.infer_image(
                p,
                conf=conf,
                iou=iou,
                save_path=save_pred,
                viz_grid=viz_grid,
                viz_cells=viz_cells,
                save_grid_path=save_grid,
            )
            results[p] = dets
        return results

'''
hyperparameters:
    # MODEL
    learning rate : gradient descent
    weight decay : this is a smol value which is used to penalise large weights. like if =0.005, loss = loss_original + weight_decay*weight^2 smol weights unaffected.
    batch_size : for epochs 
    epochs 

    # DEVICE
    device : cpu/gpu
    num_workers : no of parallel processes in cpu
    pin_memory : True for gpu, false for cpu

    # PRE-tRAINING
    load_model : if you want to lead a pre-trained model, false otherwise
    load_model_file : path to the pre-trained model, or any string if load_model is false.

    # LOAD FILES
    img_dir : test/train img dir
    label_dir : test/train label_dir
'''
LEARNING_RAtE = 1e-4
WEIGHT_DECAY = 0
BATCH_SIZE = 16
EPOCHS = 1

DEVICE = "cpu"
NUM_WORKERS = 0
PIN_MEMORY = False

LOAD_MODEL = False
LOAD_MODEL_FILE = "nah"

IMG_DIR = "/Users/tanisha/Desktop/CNNs/demo/images/train"
LABEL_DIR = "/Users/tanisha/Desktop/CNNs/demo/labels/train"


def main():
    '''
    first create the different paths of image and label directories for test and train separately:
        base path will be the path to folder where everything is stored.
        image(label)_directory_test(train) = os.path.join(base, image(label), test(train)) (base, folder, sub-folder, sub-sub-folder...)
    '''
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "infer"], default="train")
    parser.add_argument("--weights", default="", help="path to .pth/.pt (for --mode infer)")
    parser.add_argument("--img", default="", help="single image path (for --mode infer)")
    parser.add_argument("--folder", default="", help="folder of images (for --mode infer)")
    parser.add_argument("--device", default=DEVICE)  # uses your existing default
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--save", default="", help="save path (image) or output dir (folder)")
    parser.add_argument("--viz-grid", action="store_true", help="draw SxS grid")
    parser.add_argument("--viz-cells", action="store_true", help="draw raw per-cell b1/b2 boxes")
    parser.add_argument("--pred-suffix", default="_pred", help="suffix for final-pred output files")
    parser.add_argument("--grid-suffix", default="_grid", help="suffix for grid/cell viz files")

    args = parser.parse_args()

    if args.mode == "infer":
        # --- inference path (training untouched) ---
        engine = InferenceEngine(S=7, B=2, C=20, device=("cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu"))
        engine.load(args.weights)
        if args.img:
            save_path = args.save if args.save else None
            dets = engine.infer_image(args.img, conf=args.conf, iou=args.iou, save_path=save_path)
            print("Detections:", dets)
            if save_path:
                print(f"[saved] {save_path}")
        elif args.folder:
            out_dir = args.save if args.save else None
            res = engine.infer_folder(
                args.folder,
                conf=args.conf,
                iou=args.iou,
                out_dir=out_dir,
                viz_grid=args.viz_grid,
                viz_cells=args.viz_cells,
                pred_suffix=args.pred_suffix,
                grid_suffix=args.grid_suffix,
            )
            for p, dets in res.items():
                print(f"{p}: {len(dets)} dets")
            if out_dir:
                print(f"[saved] outputs in: {out_dir}")
        else:
            print("Provide --img or --folder for --mode infer")
        return


    BASE = "/Users/tanisha/Desktop/CNNs/demo"
    LABEL_DIR_TRAIN = os.path.join(BASE, "labels", "train")
    LABEL_DIR_TEST = os.path.join(BASE, "labels", "test")
    IMAGE_DIR_TRAIN = os.path.join(BASE, "images", "train")
    IMAGE_DIR_TEST = os.path.join(BASE, "images", "test")

    generate_csvs(BASE)
    csv_file_train = os.path.join(BASE, "csv", "train.csv")
    csv_file_test = os.path.join(BASE, "csv", "test.csv")

    model = YOLO_model(split_size=7, num_boxes=2, num_classes=20).to(DEVICE)
    optimiser = optim.Adam(model.parameters(), lr=LEARNING_RAtE, weight_decay=WEIGHT_DECAY)
    loss_fn = YOLO_loss(S=7, B=2, C=20)

    assert_head_shape(model, S=7, B=2, C=20)

    train_dataset = YOLO_Dataset(csv_file_train, IMAGE_DIR_TRAIN, LABEL_DIR_TRAIN, S=7, B=2, C=20, transform=transform)
    test_dataset = YOLO_Dataset(csv_file_test, IMAGE_DIR_TEST, LABEL_DIR_TEST, S=7, B=2, C=20, transform=transform)

    '''
    data loader is basically the bridge between data and training.
    now, dataset is received from yolo dataset, so the dataloader will repeatedly call the __getitem__ function from  YOLO_Dataset.
    batch size tells how many items per batch it should initialise
    shuffle means random shuffle before assigning batch
    drop last means if last batch has less than batch_size samples, then drop it.

    but it isnt storing all batches at once. it generates batches on demand.
    '''
    train_loader = DataLoader(dataset=train_dataset, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, 
                              pin_memory=PIN_MEMORY,shuffle=True, drop_last=False)
    test_loader = DataLoader(dataset=test_dataset, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, 
                              pin_memory=PIN_MEMORY,shuffle=True, drop_last=False)

    EVAL_EVERY = 5  # evaluates mAP after every 5 iterations
    for epoch in range(EPOCHS):
        if (epoch%EVAL_EVERY==0):
            pred_boxes, target_boxes = get_bboxes(train_loader, model, iou_threshold=0, threshold=0.05)
            mAP = mean_average_precision(pred_boxes, target_boxes, 0.5, "midpoint")
            print(f"[epoch {epoch}] mAP: {mAP:.4f}")
        train_fn(train_loader, model, optimiser, loss_fn)
        
    # after training epochs
    print("\n[final evaluation on test set]")
    pred_boxes, target_boxes = get_bboxes(test_loader, model, iou_threshold=0, threshold=0.05)
    mAP = mean_average_precision(pred_boxes, target_boxes, 0.5, "midpoint")
    print(f"[test set] mAP: {mAP:.4f}")

    # --- optional: save weights ---
    ckpt_path = os.path.join(BASE, "yolov1_trained.pth")
    torch.save(model.state_dict(), ckpt_path)
    print(f"[saved trained weights] {ckpt_path}")

    # --- optional: run inference immediately ---
    engine = InferenceEngine(S=7, B=2, C=20, device=DEVICE)
    engine.model = model.eval()  # reuse trained model
    out_dir = os.path.join(BASE, "viz_after_train")
    os.makedirs(out_dir, exist_ok=True)
    engine.infer_folder(
        folder=IMAGE_DIR_TEST,
        conf=0,
        iou=0,
        out_dir=out_dir,
        viz_grid=True,
        viz_cells=False
    )
    print(f"[inference done] visualizations saved to {out_dir}")


if __name__== "__main__":
    main()
        


