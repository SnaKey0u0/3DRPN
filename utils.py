import torch
import torch.nn as nn
import torch.nn.functional as F


def iou_broadcast(boxes1, boxes2):
    """
    Compute the Intersection-Over-Union of two sets of boxes.\n
    Boxes are expected to be in the format [x1, y1, z1, x2, y2, z2]
    
    input:
    - boxes1=[N,6]
    - boxes2=[M,6], boxes2 is ground truth boxes

    output:
    - iou = [N, M]
    """
    # Reshape boxes1 and boxes2 to allow broadcasting
    boxes1 = boxes1.view(-1, 1, 6)
    boxes2 = boxes2.view(1, -1, 6)
    # Compute the coordinates of the intersection boxes
    x1 = torch.max(boxes1[..., 0], boxes2[..., 0])  # 都是[36864]=9*16*16*16
    y1 = torch.max(boxes1[..., 1], boxes2[..., 1])
    z1 = torch.max(boxes1[..., 2], boxes2[..., 2])
    x2 = torch.min(boxes1[..., 3], boxes2[..., 3])
    y2 = torch.min(boxes1[..., 4], boxes2[..., 4])
    z2 = torch.min(boxes1[..., 5], boxes2[..., 5])

    # Compute the volume of the intersection boxes
    intersection = torch.clamp(x2 - x1, min=0) * torch.clamp(y2 - y1, min=0) * torch.clamp(z2 - z1, min=0)

    # Compute the volume of each box
    vol1 = (boxes1[..., 3] - boxes1[..., 0]) * (boxes1[..., 4] - boxes1[..., 1]) * (boxes1[..., 5] - boxes1[..., 2])
    vol2 = (boxes2[..., 3] - boxes2[..., 0]) * (boxes2[..., 4] - boxes2[..., 1]) * (boxes2[..., 5] - boxes2[..., 2])
    # Compute the Intersection-Over-Union
    iou = intersection / (vol1 + vol2 - intersection)

    return iou


def create_anchor_target(anchors, gt_boxes, pos_ratio=0.5, n_sample=256, n_class=2, threshold=0):
    """
    input:
    - anchors: [N, 6]
    - gt_boxes: [M, 6]
    - pos_ratio=0.5: 正樣本比例, 若正樣本不足則剩下用負樣本補齊
    - n_sample=256: 最後選取的數目
    - threshold=0: 選擇iou的門檻

    output:
    - keep_index: [n_sample], 代表選取的anchors index, 包含正負樣本
    - labels: [n_sample, n_class], one_hot_label, rpn是2, roi是6+1
    - pos_index: [n_sample*pos_ratio], 只有正樣本的index
    - pos_gt_boxes:  [n_sample*pos_ratio, 6], 正樣本匹配到iou較大的gt_box (M的其中之一)
    """
    ious = iou_broadcast(anchors, gt_boxes)

    # 找iou最大的那個框
    gt_max_ious, gt_argmax_ious = ious.max(dim=1)

    # 隨機選擇正樣本(該anchor的iou>0)，正樣本不足則可能少於128
    pos_index = torch.where(gt_max_ious > threshold)[0]
    pos_index = pos_index[torch.randperm(pos_index.numel())[: min(int(n_sample * pos_ratio), len(pos_index))]]
    pos_label = torch.full_like(pos_index, 1)

    # 隨機選擇負樣本直到256個(該anchor的iou==0)
    neg_index = torch.where(gt_max_ious <= threshold)[0]
    neg_index = neg_index[torch.randperm(neg_index.numel())[: n_sample - len(pos_index)]]
    neg_label = torch.zeros_like(neg_index)

    # 回傳一個形狀為[256,6]形狀的anchors供RPN計算loss和訓練
    keep_index = torch.cat([pos_index, neg_index])
    labels = torch.cat([pos_label, neg_label])
    labels = F.one_hot(labels, num_classes=n_class) # TODO: n_class雖然是7，但是值只有0和1

    # 只對正樣本計算錨點框的真實偏移量
    # rpn_bbox_targets = get_reg_shift(anchors[pos_index], gt_boxes[gt_argmax_ious[pos_index]])

    return keep_index, labels, pos_index, gt_boxes[gt_argmax_ious[pos_index]]


def get_reg_shift(anchors, gt_boxes):
    """
    計算bounding box targets的偏移量。

    Args:
    - anchors (torch.Tensor): [N, 6].
    - gt_boxes (torch.Tensor): [N, 6].

    Returns:
    - torch.Tensor: bounding box targets的偏移量, 形状 [N, 6].
    """
    # 分别计算坐标的差异
    dx = gt_boxes[:, 0] - anchors[:, 0]
    dy = gt_boxes[:, 1] - anchors[:, 1]
    dz = gt_boxes[:, 2] - anchors[:, 2]
    dw = gt_boxes[:, 3] - anchors[:, 3]
    dh = gt_boxes[:, 4] - anchors[:, 4]
    dd = gt_boxes[:, 5] - anchors[:, 5]

    # 将偏移量堆叠为一个张量
    targets = torch.stack((dx, dy, dz, dw, dh, dd), dim=1)

    return targets


def compute_loss(cls_preds, class_labels, reg_preds, reg_shift):
    """
    input:
    - class_logits: [N, 2], 預測的anchor分類得分
    - class_labels: [N, 2], anchor的真實標籤(one-hot編碼)
    - reg_preds: [N, 6], 預測的anchor偏移量
    - reg_shift: [N, 6], anchor的真實偏移量

    output:
    - class_loss
    - bbox_loss
    """

    # 計算分類損失
    class_loss = nn.BCEWithLogitsLoss()(cls_preds, class_labels.float())

    # 只在正樣本上計算迴歸損失
    pos_indices = torch.where(class_labels[:, 1] == 1)[0] # TODO: 正樣本可能不一定只有class_labels[:, 1]
    if pos_indices.numel() > 0:
        bbox_preds_pos = reg_preds[pos_indices]
        bbox_targets_pos = reg_shift[pos_indices]
        bbox_loss = nn.SmoothL1Loss()(bbox_preds_pos, bbox_targets_pos)
    else:
        bbox_loss = torch.tensor(0).float().to(cls_preds.device)

    return class_loss, bbox_loss


# def nms_3d(self, boxes, scores, iou_threshold=0.5):
#     """
#     boxes = [N, 6]
#     scores = [N]
#     輸出是一個形狀為 [N] 的一維張量，其中 N 是邊界框的數量。
#     這個張量中的每一個元素都是一個boolean, 表示對應的邊界框是否被保留。
#     """

#     # 初始化一個空的 mask
#     keep = torch.ones(scores.size(), dtype=torch.bool)

#     # 將分數由大到小排序
#     sorted_indices = torch.argsort(scores, descending=True)
#     boxes = boxes[sorted_indices]
#     scores = scores[sorted_indices]

#     # 遍歷每一個 box
#     for i in range(scores.size(0)):
#         # 如果 box 已經被移除，則跳過
#         if not keep[i]:
#             continue

#         # 獲取當前 box 和其餘 box 的 IoU
#         ious = torch.tensor([self.iou_broadcast(boxes[i], boxes[j]) for j in range(i + 1, scores.size(0))])

#         # 移除與當前 box IoU 大於閾值的 box，代表2個box高度重疊
#         remove = ious > iou_threshold
#         # print("remove", remove)
#         keep[i + 1 :] &= ~remove

#     return keep
