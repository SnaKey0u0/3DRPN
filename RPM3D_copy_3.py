import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from einops import rearrange
from utils import *
import time


class RPN3D(nn.Module):
    def __init__(self, mode, sizes=[8, 16, 24], ratios=[0.5, 1, 2], feature_map_shape=[16, 16, 16]):
        """
        init:
        - mode: "train" or "val"
        - sizes: [8, 16, 24]
        - ratios: [0.5, 1, 2]
        - feature_map_shape: [16, 16, 16]
        """
        super(RPN3D, self).__init__()
        self.mode = mode
        self.sizes = sizes
        self.ratios = ratios
        self.feature_map_shape = feature_map_shape
        self.conv = nn.Conv3d(256, 256, kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.softmax = nn.Softmax(dim=-1)
        n_anchor = 9
        self.cls_layer = nn.Conv3d(256, n_anchor * 2, kernel_size=1, stride=1)
        self.reg_layer = nn.Conv3d(256, n_anchor * 6, kernel_size=1, stride=1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.nms_threshold = 0.7

        # 初始化卷積層的權重和偏差
        self._initialize_weights()

        # 初始化anchors
        self.anchors = self.generate_anchor_grid(self.sizes, self.ratios, self.feature_map_shape)

    def forward(self, x, gt_box):
        """
        input:
        - x=[1,256,16,16,16]
        - gt_boxes=[M,6]

        output:
        - proposals=[N,6]
        - scores=[N]
        """
        x = self.conv(x)  # [1, 256, 16, 16, 16]
        x = self.relu(x)
        # 經過2個分支卷積
        cls_preds = rearrange(self.cls_layer(x), "B (K N) H W D -> (B K H W D) N", K=9, N=2)  # [36864, 2]
        cls_preds = self.softmax(cls_preds)
        reg_preds = rearrange(self.reg_layer(x), "B (K N) H W D -> (B K H W D) N", K=9, N=6)  # [36864, 6]

        # 座標加上回歸並限制邊界
        anchors_shift = self.anchors.clone()  # 創建錨點的副本
        anchors_shifted = anchors_shift + reg_preds
        anchors_shifted = anchors_shifted.clamp(min=0, max=256)

        # 從上萬個anchors挑128正樣本128負樣本計算loss值
        # TODO rpn_bbox_loss值可能會很大，因為判定正樣本的 iou threshold 很寬鬆
        if self.mode == "train":
            keep_index, rpn_class_labels, pos_index, rpn_pos_box = create_anchor_target(anchors_shifted, gt_box)
            rpn_cls_preds = cls_preds[keep_index]
            rpn_reg_preds = reg_preds[pos_index]
            rpn_reg_shift = get_reg_shift(anchors_shifted[pos_index], rpn_pos_box)
            rpn_cls_loss, rpn_reg_loss = compute_loss(rpn_cls_preds, rpn_class_labels, rpn_reg_preds, rpn_reg_shift)
            print("loss", rpn_cls_loss.item(), rpn_reg_loss.item())
        else:
            rpn_cls_loss, rpn_reg_loss = None, None

        # 從上萬個anchors挑信心分數高的k個
        objectness = cls_preds[..., 1]  # 假設物體的類別索引為 1 => [36864]
        objectness.fill_(1)  # TODO 為了方便測試，假設信心分數都是1
        scores, top_indices = torch.topk(objectness, k=2048)
        proposals = anchors_shifted[top_indices]

        # NMS刪除重複框
        proposals = self.nms_3D(proposals, scores, self.nms_threshold)

        # TODO: 可以再使用topk繼續縮小範圍

        return proposals, scores, rpn_cls_loss, rpn_reg_loss

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def generate_anchor_grid(self, sizes, ratios, feature_map_shape):
        """
        - Generate a grid of anchor boxes with the specified sizes and ratios, 
        for a feature map of the specified shape.
        - return shape = [1, 9, 16, 16, 16, 6]
        """

        # Create a grid of points in the feature map
        grid_x, grid_y, grid_z = torch.meshgrid(
            torch.arange(feature_map_shape[0], device=self.device),
            torch.arange(feature_map_shape[1], device=self.device),
            torch.arange(feature_map_shape[2], device=self.device),
            indexing="ij",
        )

        # Scale the grid by the anchor stride
        stride = 16  # Assume the stride is 16
        grid_x = grid_x * stride + 8
        grid_y = grid_y * stride + 8
        grid_z = grid_z * stride + 8

        # Generate a set of anchors for each grid point
        anchors = []
        for size in sizes:
            for ratio in ratios:
                # Compute the dimensions of the anchor
                h = size * ratio
                w = size * 1 / ratio
                d = size

                # Compute the coordinates of the anchor
                x1 = grid_x - 0.5 * w
                y1 = grid_y - 0.5 * h
                z1 = grid_z - 0.5 * d
                x2 = grid_x + 0.5 * w
                y2 = grid_y + 0.5 * h
                z2 = grid_z + 0.5 * d

                # Concatenate the coordinates and add to the list of anchors
                anchor = torch.stack([x1, y1, z1, x2, y2, z2], dim=-1)
                anchors.append(anchor)

        # Concatenate all the anchors into a single tensor
        anchors = torch.stack(anchors, dim=0)
        return anchors.view(-1, 6)

    def nms_3D(self, proposals, scores, iou_threshold):
        # 根據信心分數排序
        _, indices = scores.sort(descending=True)
        proposals = proposals[indices]

        # 計算IoU
        iou_matrix = iou_broadcast(proposals, proposals)

        # NMS
        keep = []
        while indices.numel() > 0:
            i = indices[0]  # 選擇當前最大的信心分數
            keep.append(i)

            if indices.numel() == 1:
                break

            # 找到與當前錨點IoU小於閾值的錨點
            idx = torch.where(iou_matrix[i, indices[1:]] < iou_threshold)[0]
            indices = indices[idx + 1]
        return proposals[torch.tensor(keep)]

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rpn = RPN3D("train").to(device)
    feature = torch.rand(1, 256, 16, 16, 16).to(device)
    gt_box = torch.tensor([[52, 52, 52, 60, 60, 60]]).to(device)
    proposals, scores, rpn_class_loss, rpn_bbox_loss = rpn(feature, gt_box)
    print()

    # # Compute the classification loss
    # cls_loss = F.cross_entropy(final_scores, gt_labels)

    # # Compute the regression loss
    # reg_loss = F.smooth_l1_loss(final_anchors, gt_boxes)

    # =================================================================
    # import torch
    # from torchvision.ops import roi_pool

    # # 假設你已經有了一個特徵圖和一些RoIs
    # features = torch.randn(1, 512, 7, 7)  # 特徵圖，形狀為(批次大小, 通道數, 高, 寬)
    # rois = torch.tensor([[0.0, 52.0, 52.0, 60.0, 60.0], [0.0, 50.0, 50.0, 60.0, 60.0]])  # RoIs，形狀為(N, 5)

    # # 使用roi_pool進行ROI Pooling
    # output = roi_pool(features, rois, output_size=(7, 7))
    # print(output.size())

    # 現在，output是一個形狀為(N, 512, 7, 7)的張量，其中N是RoIs的數量
