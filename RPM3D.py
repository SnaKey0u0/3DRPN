import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F


class RPN3D(nn.Module):
    def __init__(self, sizes=[8, 16, 24], ratios=[0.5, 1, 2], feature_map_shape=[16, 16, 16]):
        super(RPN3D, self).__init__()
        self.sizes = sizes
        self.ratios = ratios
        self.feature_map_shape = feature_map_shape
        self.conv1 = nn.Conv3d(256, 256, kernel_size=3, stride=1, padding=1)
        self.relu1 = nn.ReLU(inplace=True)
        self.softmax = nn.Softmax(dim=-1)
        n_anchor = 9
        self.cls_layer = nn.Conv3d(256, n_anchor * 2, kernel_size=1, stride=1)
        self.reg_layer = nn.Conv3d(256, n_anchor * 6, kernel_size=1, stride=1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 初始化卷積層的權重和偏差
        self._initialize_weights()

        # 初始化anchors
        self.anchors = self.generate_anchor_grid(self.sizes, self.ratios, self.feature_map_shape)

    def forward(self, x, gt_box):
        x = self.conv1(x)  # [1, 256, 16, 16, 16]
        x = self.relu1(x)

        # 經過2個分支卷積
        cls_preds = self.cls_layer(x).view(1, 2, 9, 16, 16, 16).permute(0, 2, 3, 4, 5, 1)  # [1, 9, 16, 16, 16, 2]
        cls_preds = self.softmax(cls_preds)
        reg_preds = self.reg_layer(x).view(1, 6, 9, 16, 16, 16).permute(0, 2, 3, 4, 5, 1)  # [1, 9, 16, 16, 16, 6]

        # 計算9個形狀所有anchor的iou
        # ious = list()
        # for anchor in self.anchors[0]: # one batch
        #     temp_ious = [self.iou(anchor.view(-1, 6)[i], gt_box) for i in range(anchor.view(-1, 6).shape[0])]
        #     ious.append(temp_ious)
        # ious = torch.tensor(ious) # [9, 4096]
        ious = self.iou_broadcast(self.anchors.view(-1, 6), gt_box)  # [36864]=9*16*16*16

        # 選擇具有高物體概率的錨點框
        objectness = cls_preds[..., 1]  # 假設物體的類別索引為 1
        objectness.fill_(1)  # TODO
        high_objectness_mask = objectness > 0.5  # 選擇物體概率大於 0.5 的錨點框

        # 選擇具有高 IoU 的錨點框
        ious = ious.view(1, 9, 16, 16, 16)  # 選擇 IoU 大於 0.5 的錨點框
        print("最高匹配的錨點框分數", ious.max())
        high_iou_mask = ious > 0.5
        print(high_iou_mask.size(), high_iou_mask.max())

        # 結合兩個條件
        mask = high_objectness_mask & high_iou_mask

        # 使用 mask 來選擇錨點框、cls_preds 和 reg_preds
        selected_anchors = self.anchors[mask, :]  # [N,6]
        selected_cls_preds = cls_preds[mask, :]  # [N,2]
        selected_reg_preds = reg_preds[mask, :]  # [N,6]

        # print(selected_anchors)

        # 應用回歸預測
        adjusted_anchors = selected_anchors + selected_reg_preds
        scores = selected_cls_preds[:, 1]  # 假設物體的類別索引為 1

        # 進行非最大抑制(NMS)
        keep = self.nms_3d(adjusted_anchors, scores, 0.5)  # 使用 0.5 作為 NMS 的閾值

        # 得到最終的box和分數
        final_anchors = adjusted_anchors[keep]
        final_scores = scores[keep]

        return final_anchors, final_scores

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def generate_anchor_grid(self, sizes, ratios, feature_map_shape):
        """
        Generate a grid of anchor boxes with the specified sizes and ratios, for a
        feature map of the specified shape.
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

        return anchors.unsqueeze(0)

    # def iou(self, box1, box2):
    #     """
    #     Compute the Intersection-Over-Union of two given boxes.
    #     Boxes are expected to be in the format [x1, y1, z1, x2, y2, z2]
    #     """
    #     # print(box1.size(), box2.size())
    #     # Compute the coordinates of the intersection box
    #     x1 = max(box1[0], box2[0])
    #     y1 = max(box1[1], box2[1])
    #     z1 = max(box1[2], box2[2])
    #     x2 = min(box1[3], box2[3])
    #     y2 = min(box1[4], box2[4])
    #     z2 = min(box1[5], box2[5])

    #     # Compute the volume of the intersection box
    #     intersection = max(0, x2 - x1 + 1) * max(0, y2 - y1 + 1) * max(0, z2 - z1 + 1)

    #     # Compute the volume of each box
    #     vol1 = (box1[3] - box1[0] + 1) * (box1[4] - box1[1] + 1) * (box1[5] - box1[2] + 1)
    #     vol2 = (box2[3] - box2[0] + 1) * (box2[4] - box2[1] + 1) * (box2[5] - box2[2] + 1)

    #     # Compute the Intersection-Over-Union
    #     iou = intersection / (vol1 + vol2 - intersection)
    #     return iou

    def iou_broadcast(self, boxes1, boxes2):
        """
        Compute the Intersection-Over-Union of two sets of boxes.
        Boxes are expected to be in the format [x1, y1, z1, x2, y2, z2]
        boxes1=[N,6], boxes2=[M,6], boxes2 is ground truth boxes
        """
        
        # Compute the coordinates of the intersection boxes
        x1 = torch.max(boxes1[..., 0], boxes2[..., 0])  # 都是[36864]=9*16*16*16
        y1 = torch.max(boxes1[..., 1], boxes2[..., 1])
        z1 = torch.max(boxes1[..., 2], boxes2[..., 2])
        x2 = torch.min(boxes1[..., 3], boxes2[..., 3])
        y2 = torch.min(boxes1[..., 4], boxes2[..., 4])
        z2 = torch.min(boxes1[..., 5], boxes2[..., 5])

        # Compute the volume of the intersection boxes
        intersection = (
            torch.clamp(x2 - x1, min=0) * torch.clamp(y2 - y1, min=0) * torch.clamp(z2 - z1, min=0)
        )

        # Compute the volume of each box
        vol1 = (
            (boxes1[..., 3] - boxes1[..., 0])
            * (boxes1[..., 4] - boxes1[..., 1])
            * (boxes1[..., 5] - boxes1[..., 2])
        )
        vol2 = (
            (boxes2[..., 3] - boxes2[..., 0])
            * (boxes2[..., 4] - boxes2[..., 1])
            * (boxes2[..., 5] - boxes2[..., 2])
        )
        # Compute the Intersection-Over-Union
        iou = intersection / (vol1 + vol2 - intersection)
        return iou

    def nms_3d(self, boxes, scores, iou_threshold=0.5):
        # 初始化一個空的 mask
        keep = torch.ones(scores.size(), dtype=torch.bool)

        # 將分數由大到小排序
        sorted_indices = torch.argsort(scores, descending=True)
        boxes = boxes[sorted_indices]
        scores = scores[sorted_indices]
        print("nms前的候選框")
        print(boxes, boxes.size())
        print(scores, scores.size())

        # 遍歷每一個 box
        for i in range(scores.size(0)):
            # 如果 box 已經被移除，則跳過
            if not keep[i]:
                continue

            # 獲取當前 box 和其餘 box 的 IoU
            ious = torch.tensor([self.iou_broadcast(boxes[i], boxes[j]) for j in range(i + 1, scores.size(0))])

            # 移除與當前 box IoU 大於閾值的 box，代表2個box高度重疊
            remove = ious > iou_threshold
            # print("remove", remove)
            keep[i + 1 :] &= ~remove

        # 輸出是一個形狀為 [N] 的一維張量，其中 N 是邊界框的數量。這個張量中的每一個元素都是一個boolean，表示對應的邊界框是否被保留。
        return keep


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rpn = RPN3D().to(device)
    feature = torch.rand(1,256,16,16,16).to(device)
    gt_box = torch.tensor([[50, 50, 50, 60, 60, 60]]).to(device)
    final_anchors, final_scores = rpn(feature, gt_box)
    print("nms後的候選框")
    print(final_anchors, final_anchors.size())
    print(final_scores, final_scores.size())

    # # Compute the classification loss
    # cls_loss = F.cross_entropy(final_scores, gt_labels)

    # # Compute the regression loss
    # reg_loss = F.smooth_l1_loss(final_anchors, gt_boxes)

    import torch
    from torchvision.ops import roi_pool

    # 假設你已經有了一個特徵圖和一些RoIs
    features = torch.randn(1, 512, 7, 7)  # 特徵圖，形狀為(批次大小, 通道數, 高, 寬)
    rois = torch.tensor([[0., 52., 52., 60., 60.], [0., 50., 50., 60., 60.]])  # RoIs，形狀為(N, 5)

    # 使用roi_pool進行ROI Pooling
    output = roi_pool(features, rois, output_size=(7, 7))
    print(output.size())

    # 現在，output是一個形狀為(N, 512, 7, 7)的張量，其中N是RoIs的數量

