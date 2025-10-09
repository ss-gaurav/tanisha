import os
import csv
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from collections import Counter
import torchvision.transforms as T
from PIL import Image, ImageDraw, ImageFont

def intersection_over_union(boxes_preds, boxes_labels, box_format="midpoint", eps=1e-6):
    """
    IoU for 4D boxes. Supports:
      - box_format="midpoint": [x_center, y_center, width, height]
      - box_format="corners":  [x1, y1, x2, y2]
    Accepts list/np/torch; returns a scalar float if 1D, else tensor-wise IoU.
    """
    import torch

    def to_corners(box):
        # box: [..., 4]
        if box_format == "corners":
            x1, y1, x2, y2 = box[..., 0], box[..., 1], box[..., 2], box[..., 3]
        elif box_format == "midpoint":
            xc, yc, w, h = box[..., 0], box[..., 1], box[..., 2], box[..., 3]
            x1 = xc - w / 2
            y1 = yc - h / 2
            x2 = xc + w / 2
            y2 = yc + h / 2
        else:
            raise ValueError(f"Unknown box_format: {box_format}")
        return x1, y1, x2, y2

    # convert to tensors
    if not isinstance(boxes_preds, torch.Tensor):
        boxes_preds = torch.tensor(boxes_preds, dtype=torch.float32)
    if not isinstance(boxes_labels, torch.Tensor):
        boxes_labels = torch.tensor(boxes_labels, dtype=torch.float32)

    x1_p, y1_p, x2_p, y2_p = to_corners(boxes_preds)
    x1_t, y1_t, x2_t, y2_t = to_corners(boxes_labels)

    # intersection
    inter_x1 = torch.max(x1_p, x1_t)
    inter_y1 = torch.max(y1_p, y1_t)
    inter_x2 = torch.min(x2_p, x2_t)
    inter_y2 = torch.min(y2_p, y2_t)

    inter_w = torch.clamp(inter_x2 - inter_x1, min=0.0)
    inter_h = torch.clamp(inter_y2 - inter_y1, min=0.0)
    intersection = inter_w * inter_h

    # areas & union
    area_p = torch.clamp(x2_p - x1_p, min=0.0) * torch.clamp(y2_p - y1_p, min=0.0)
    area_t = torch.clamp(x2_t - x1_t, min=0.0) * torch.clamp(y2_t - y1_t, min=0.0)
    union = area_p + area_t - intersection + eps

    return intersection / union


def generate_csvs(base_dir, output_folder="csv"):
    '''
    input folders: image and label base
    output folders : csv files
    '''
    image_base = os.path.join(base_dir, "images")
    labels_base = os.path.join(base_dir, "labels")

    out_dir = os.path.join(base_dir, output_folder)
    os.makedirs(out_dir, exist_ok=True) #if out_dir already exists, continues inside it only without throwing errors.

    for split in ["train", "test"]: #loop over train and test (names of the folders)
        img_dir = os.path.join(image_base, split)
        labels_dir = os.path.join(labels_base, split)
        csv_path = os.path.join(out_dir, f"{split}.csv")    # creates train/test.csv files in csv folder.

        '''
        open a the csv_path file in write mode (writes a new file or overwrites if the file already exists)
            initiate a writer who knows how to write in the csv file.
            give the writer headings to write.
            now iterate through the image dir and keep addiing lines (image_name, label_name)

        '''
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["images", "labels"])

            for filename in os.listdir(img_dir):
                if (filename.endswith((".jpg", ".png", ".jpeg"))):
                    label_name = os.path.splitext(filename)[0]+".txt"   # splitext splits at the "." to split filename and extension.
                    label_path = os.path.join(labels_dir, label_name)
                    if os.path.exists(label_path):
                        writer.writerow([filename, label_name])
                    else:
                        print(f"Missing label for {filename}")

        print(f"✅ {split}.csv created at: {csv_path}")

def assert_head_shape(model, S=7, B=2, C=20):
    #checks if the model output is as expected (number of neurons in output)
    last = model.fcs[-1]
    expected = S*S*(B*5 + C)
    got = getattr(last, "out_features", None)
    assert got==expected, f"Head out_features={got} != expected {expected} (S={S}, C={C}, B={B})"

def train_fn(train_loader, model, optimiser, loss_fn, DEVICE="cpu"):
    mean_loss = []
    # train loader gives batch index, all images in that batch and all corresponding labels.
    for batch_index, (x,y) in enumerate(train_loader):
        x,y = x.to(DEVICE), y.to(DEVICE)
        out = model(x)
        loss = loss_fn(out,y)
        mean_loss.append(loss.item())           
        optimiser.zero_grad()                   #return gradients to zero for next batch.
        loss.backward()                         #back propagation
        optimiser.step()                        #weights updated
    print (f"Mean loss was {sum(mean_loss)/len(mean_loss)}")

def convert_cellboxes(out, S=7, is_preds=True):
    '''
    usecase : to make the GT labels NxSxSx30 instead of NxSxSx25 for easier comparison.
    if is_preds=True, expected : 30
    if is_preds=False, expected : 25 : duplicate the last box coordinates and objectness into the 25:30 values.
    '''
    # first check if dimensions are correct :)
    if (out.ndim==2):
        # flat predictions, Nx(SxSx30)
        # if target is flat, raise error, if predictions are flat, reshape them
        if not is_preds:
            raise ValueError("2D flattened targets")
        out = out.reshape(out.shape[0], S, S, 30)
    elif (out.ndim==4):
        pass
    else:
        raise ValueError(f"Unexpected tensor shape for convert_cellboxes: {tuple(out.shape)}")

    # now check if predictions have correct dimension, and do nothing if correct and return
    if is_preds:
        if out.shape[-1] != 30:
            raise ValueError(f"Predictions must have last dim=30, got {out.shape}")
        return out.to("cpu")
    
    # after this all processing is done for targets
    if out.shape[-1]!=25:
        raise ValueError(f"Targets must have last dim=25, got {out.shape}")
    
    # now prepare a "fake" target tensor which has dim N,S,S,30
    out = out.to("cpu")
    N = out.shape[0]
    fake = torch.zeros((N,S,S,30), dtype=out.dtype)

    # class probabilites of fake are same as that of out. confidences at 20 and 25 are copied, and box coords at 21:25 are copied to 21:25 and 26:30
    fake[..., :20] = out[..., :20]
    fake[..., 20] = out[..., 20]
    fake[..., 25] = out[..., 20]
    fake[..., 21:25] = out[..., 21:25]
    fake[..., 26:30] = out[..., 21:25]

    return fake

def cellboxes_to_candidates(out, S=7, is_preds=True):
    import torch
    from torch.nn import functional as F
    if not is_preds:
        # out: [N, S, S, 25]
        N = out.shape[0]
        obj = out[..., 20]                         # [N,S,S] 0/1
        mask = (obj == 1)

        # class ids for all cells; we'll mask later
        class_id_all = out[..., :20].argmax(dim=-1)  # [N,S,S]

        if mask.sum() == 0:
            return [[] for _ in range(N)]

        xywh = out[..., 21:25]                     # [N,S,S,4]
        candidates_per_img = []
        for n in range(N):
            m = mask[n]                            # [S,S]
            if m.sum() == 0:
                candidates_per_img.append([])
                continue

            cls = class_id_all[n][m].unsqueeze(-1).float()     # [K,1]
            conf = torch.ones((cls.shape[0], 1), device=out.device)  # [K,1]

            pos = m.nonzero(as_tuple=False)         # [K,2] (i,j)
            i = pos[:, 0].float()
            j = pos[:, 1].float()
            xywh_cell = xywh[n][m]                  # [K,4]
            x = (j + xywh_cell[:, 0]) / S
            y = (i + xywh_cell[:, 1]) / S
            w = xywh_cell[:, 2] / S
            h = xywh_cell[:, 3] / S

            boxes = torch.stack([cls.squeeze(-1), conf.squeeze(-1), x, y, w, h], dim=1)
            candidates_per_img.append(boxes.tolist())
        return candidates_per_img

    '''
    here, out is the output from the model (batch_size x S x S x 30)
    is_preds is basically True if out is model predictions and False if out is ground truth labels.
    we finally want to output the best box candidate with the class ID and class probability (Nx(SxS)x6)
    '''        
    # -------- Predictions path (out: [N,S,S,30]) --------
    conv = convert_cellboxes(out, S=S, is_preds=True)      # [N,S,S,30]
    N = conv.shape[0]
    conv = conv.reshape(N, S*S, 30)                        # [N,49,30]

    #reshape to flatten grid cells, and find class id using softmax 
    # class scores -> probs
    class_logits = conv[..., :20]                          # [N,49,20]
    class_probs = F.softmax(class_logits, dim=-1)          # [N,49,20]
    class_conf, class_id = torch.max(class_probs, dim=-1)  # [N,49], [N,49]
    class_id   = class_id.unsqueeze(-1).float()            # [N,49,1]
    class_conf = class_conf.unsqueeze(-1)                  # [N,49,1]

    # now find the best box of the two using confidence/objectness values (can't use ious here)
    # choose the better of the two boxes by objectness/conf
    conf1 = conv[..., 20:21]                               # [N,49,1]
    box1  = conv[..., 21:25]                               # [N,49,4]
    conf2 = conv[..., 25:26]                               # [N,49,1]
    box2  = conv[..., 26:30]                               # [N,49,4]
    use_box1   = (conf1 >= conf2)                          # [N,49,1]
    best_conf  = torch.where(use_box1, conf1, conf2)       # [N,49,1]
    best_box   = torch.where(use_box1, box1, box2)         # [N,49,4]

    # final score = objectness * class probability
    final_score = best_conf * class_conf                   # [N,49,1]

    # keep everything here; NMS later
    keep = torch.ones((N, S*S), dtype=torch.bool, device=conv.device)

    # pack: [class_id, score, x, y, w, h]
    packed = torch.cat([class_id, final_score, best_box], dim=-1)  # [N,49,6]

    out_lists = []
    for i in range(N):
        rows = packed[i][keep[i]].tolist()
        out_lists.append(rows)
    return out_lists                   
    conv = convert_cellboxes(out, S=7, is_preds=is_preds)
    N = conv.shape[0]
    conv = conv.reshape(N, S*S, 30)

    conv = conv.reshape(out.shape[0], S*S, 30).to("cpu")
    class_logits = conv[..., :20]
    class_probs = F.softmax(class_logits, dim=-1)
    class_conf, class_ID = torch.max(class_probs, dim=-1)   # N, SxS
    class_id = class_id.unsqueeze(-1).float()              # [N, S*S, 1]
    class_conf = class_conf.unsqueeze(-1)                  # [N, S*S, 1]

    conf1, box1 = conv[..., 20], conv[..., 21:25]
    conf2, box2 = conv[..., 25], conv[..., 26:30]
    use_box1 = (conf1 >= conf2)
    best_conf = torch.where(use_box1, conf1, conf2)     # if use_box1 = true, then conf1, else conf2
    best_box = torch.where(use_box1, box1, box2)

    # final confidence = objectness x confidence of box
    final_score = best_conf*class_conf

    # for target, create a true/false boolean if object is present or not. for predictions, don't discard anything yet, we will do it through NMS
    if not is_preds:
        keep = (best_conf > 0.5).squeeze(-1) 
    else:
        keep = torch.ones((N, S*S), dtype=torch.bool, device=conv.device)       # all true
    
    # packed just concatenates the results into N,SxS,6 vector
    packed = torch.cat([class_id, final_score, best_box], dim=-1) # [N, S*S, 6]
    out_lists = []
    for i in range(N):
        rows = packed[i][keep[i]].tolist()  # for each image, only keeps the rows which have an object, i.e, 49 for preds and true values for targets.
        out_lists.append(rows)      # [[img1 rows], [img2 rows], ...]
    return out_lists        # list of bboxes

def non_max_suppression(bboxes, iou_threshold=0.5, threshold=0.4, box_format="corners"):
    '''
    bboxes : SxSx6 (list of lists) (per image)
    format of bboxes : [class_id, confidence_score, x1, y1, x2, y2]
    iou threshold : how much each box can overlap before one is discarded.
    threshold : reject all boxes with confidence lower than this
    '''    
    assert type(bboxes)==list   #ensure list 

    # reject low confidence boxes:
    bboxes = [b for b in bboxes 
                if ((b[1].item() if hasattr(b[1], "item") 
                else (b[1][0] if isinstance(b[1], (list, tuple)) else b[1]))) > threshold]

    # sort bboxes in descending order:
    bboxes = sorted(bboxes, key=lambda x: x[1], reverse=True)

    boxes_after_nms = []
    while bboxes:
        #choose box with highest confidence and remove it:
        chosen_box = bboxes.pop(0)

        '''
        for all the remaining boxes in bboxes, check two things: 
            if class id of both boxes is different, keep that box.
            if iou of that box and chosen box is less than threshold, keep that box.
        '''
        bboxes = [
            box for box in bboxes
            if box[0]!=chosen_box[0] or 
                intersection_over_union(torch.tensor(chosen_box[2:]), torch.tensor(box[2:]), box_format=box_format) < iou_threshold
        ]
        boxes_after_nms.append(chosen_box)
        
    return boxes_after_nms

def get_bboxes(loader, model, iou_threshold, threshold, pred_format="cells", box_format="midpoint", device="cpu"):
    all_pred_boxes = []
    all_true_boxes = []

    model.eval()
    train_index= 0  # gives each image a unique index. batch1 img(0-8): index 0-7, batch2 img(0-8): index 8-15...
    
    for batch_index, (x, labels) in enumerate(loader):  #per batch
        x = x.to(device)
        labels = labels.to(device)
    
        with torch.no_grad():       # basically i dont want to store computations, or prepare dynamic tensors and all during inference, so i dont want my model to be prepared to calculate gradients
            predictions = model(x)  # just predictions no training
        
        batch_size = x.shape[0]
        true_bboxes = cellboxes_to_candidates(labels, S=7, is_preds=False)
        pred_bboxes = cellboxes_to_candidates(predictions, S=7, is_preds=True)

        for index in range(batch_size):
            nms_boxes = non_max_suppression(pred_bboxes, iou_threshold=iou_threshold, threshold=threshold, box_format=box_format)
            for nms_box in nms_boxes:
                all_pred_boxes.append([train_index] + nms_box)
            for box in true_bboxes[index]:
                all_true_boxes.append([train_index]+box)
            train_index+=1

    model.train()
    return all_pred_boxes, all_true_boxes

def mean_average_precision(pred_boxes, true_boxes, iou_threshold=0.5, box_format="midpoint", num_classes=20):
    # pred boxes is a list of lists where each index stores image label, and the box coordinates and all
    avg_precisions = []     # stores average precisions for each class
    epsilon = 1e-6      # avoid division by zero

    for c in range(num_classes):        # computing for per class
        detections = []
        ground_truths = []
        for detection in pred_boxes:
            if detection[1]==c:
                detections.append(detection)
        
        for gt in true_boxes:
            if gt[1]==c:
                ground_truths.append(gt)
        
        amount_bboxes = Counter([gt[0] for gt in ground_truths])        # number of gts per image. returns: {0:3, 1:4,...} which means img0 has 3 gts
        for key, val in amount_bboxes.items():
            amount_bboxes[key] = torch.zeros(val)       # returns: {0:tensor([0,0,0]), 1:tensor([0,0,0,0])}
        
        detections.sort(key=lambda x: x[2], reverse=True)   # for each class across all images sort according to confidence scores

        # initialise true positives and false positives
        TP = torch.zeros(len(detections))
        FP = torch.zeros(len(detections))
        total_true_boxes = len(ground_truths)

        if total_true_boxes==0:
            continue
        
        # filter detections per image. after this we will have detections per class per image
        for detection_index, detection in enumerate(detections):
            ground_truth_image = [box for box in ground_truths if box[0]==detection[0]]     # stores ground truths corresponding to one image.
            num_gts_image = len(ground_truth_image)
            best_iou = 0

            for index, gt in enumerate(ground_truth_image):
                iou = intersection_over_union(torch.tensor(detection[3:]), torch.tensor(gt[3:]), box_format=box_format)
                if (iou>best_iou):
                    best_iou = iou
                    best_gt_index = index       # way to mark that this ground truth has been utilised
            
            '''
            if best iou > threshold and the corresponding ground truth is not matched yet, then true positive
            else if best iou > threshold but the corresponding ground truth is matched, then false positive
            else if best iou < threshold then also false positive
            '''
            if best_iou>iou_threshold:
                if amount_bboxes[detection[0]][best_gt_index]==0:
                    TP[detection_index]=1
                    amount_bboxes[detection[0]][best_gt_index] = 1
                else:
                    FP[detection_index] = 1
            else:
                FP[detection_index] = 1
            
            TP_cumsum = torch.cumsum(TP, dim=0)
            FP_cumsum = torch.cumsum(FP, dim=0)
            recalls = TP_cumsum / (total_true_boxes + epsilon)
            precisions = torch.divide(TP_cumsum, (TP_cumsum + FP_cumsum + epsilon))
            precisions = torch.cat((torch.tensor([1]), precisions))
            recalls = torch.cat((torch.tensor([0]), recalls))
            # torch.trapz for numerical integration
            avg_precisions.append(torch.trapz(precisions, recalls))

    return 0.0 if len(avg_precisions) == 0 else sum(avg_precisions) / len(avg_precisions)


# ----- only for inference ----- #

def _box_iou_xyxy(a, b):
    if a.numel() == 0 or b.numel() == 0:
        return a.new_zeros((a.size(0), b.size(0)))
    tl = torch.max(a[:, None, :2], b[None, :, :2])
    br = torch.min(a[:, None, 2:], b[None, :, 2:])
    wh = (br - tl).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / (union + 1e-6)

def _nms_xyxy(boxes, scores, iou_thr=0.45):
    if boxes.numel() == 0:
        return []
    keep = []
    idxs = scores.argsort(descending=True)
    while idxs.numel():
        i = idxs[0].item()
        keep.append(i)
        if idxs.numel() == 1:
            break
        iou = _box_iou_xyxy(boxes[i].unsqueeze(0), boxes[idxs[1:]])[0]
        idxs = idxs[1:][iou <= iou_thr]
    return keep

@torch.no_grad()
def _decode_head(pred_cell, img_w, img_h, S=7, B=2, C=20, conf_thresh=0.25, iou_thresh=0.45):
    """
    pred_cell: (S,S,C+5B). Your head layout:
      0:C      = class logits
      C:C+4    = box1 xywh (cell-rel, 0..1)
      C+4:C+5  = box1 conf
      C+5:C+9  = box2 xywh
      C+9:C+10 = box2 conf
    Returns list of {'cls', 'score', 'xyxy'}
    """
    D = C + 5*B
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
            cprob, cls_idx = float(cprob.item()), int(cls_idx.item())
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
                dets.append({"cls": cls_idx, "score": score, "xyxy": (x1, y1, x2, y2)})

    if not dets:
        return dets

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
def load_trained_model(YOLO_model, weights_path, device="cpu", S=7, B=2, C=20, in_channels=3):
    """
    Non-intrusive loader: constructs YOLO_model and loads state_dict.
    Does not touch your training loop or hyperparams.
    """
    model = YOLO_model(split_size=S, num_boxes=B, num_classes=C, in_channels=in_channels).to(device).eval()
    if weights_path and os.path.isfile(weights_path):
        ckpt = torch.load(weights_path, map_location=device)
        state = ckpt.get("state_dict", ckpt)
        try:
            model.load_state_dict(state, strict=True)
        except Exception:
            model.load_state_dict(state, strict=False)
        print(f"[loaded] {weights_path}")
    else:
        print("[warn] weights not found or empty; using random-init model")
    return model

@torch.no_grad()
def quick_infer(weights_path, image_path, device="cpu",
                S=7, B=2, C=20, conf=0.25, iou=0.45,
                save_path=None, class_names=None):
    """
    Minimal “just forward() + tiny post” path.
    1) load model (eval)
    2) preprocess exactly like training (Resize(448,448), ToTensor)
    3) forward -> reshape -> decode -> (optional) draw+save
    """
    model = load_trained_model(weights_path, device=device, S=S, B=B, C=C)
    img = Image.open(image_path).convert("RGB")
    W, H = img.size

    tfm = T.Compose([T.Resize((448, 448)), T.ToTensor()])
    x = tfm(img).unsqueeze(0).to(device)

    out = model(x)                              # (1, S*S*(C+5B))
    D = C + 5*B
    pred = out.view(1, S, S, D)[0].cpu()        # (S,S,D)

    dets = _decode_head(pred, img_w=W, img_h=H, S=S, B=B, C=C,
                        conf_thresh=conf, iou_thresh=iou)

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
            label = f"{class_names[d['cls']] if class_names else d['cls']}: {d['score']:.2f}"
            draw.text((x1, max(0, y1 - 12)), label, fill=(255, 0, 0), font=font)
        vis.save(save_path)
    return dets





        




        


        
