import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import *
from einops import rearrange


def roi_align_3d(features, proposals, output_size=[4, 4, 4], downsample_rate=16.0):
    """
    Args:
        features (Tensor[N, C, H, W, D]): input feature map.
        proposals (Tensor[K, 6]): bounding boxes. First column is the index of the feature map,
            followed by 3D coordinates (x1, y1, z1, x2, y2, z2).
        output_size (tuple): size of the output after the cropping is performed, as (H, W, D).
        downsample_rate (float): downsampleing rate of the feature map.
    Returns:
        output (Tensor[K, C, H, W, D]): The cropped and resized RoI Align feature maps.
    TODO : for loop是否可用grid_sample 加速?
    """
    proposals = proposals.float()
    proposals /= downsample_rate

    pre_output = []
    for proposal in proposals:
        start_x = torch.clamp(torch.round(proposal[0]), 0, features.shape[2]).long()
        start_y = torch.clamp(torch.round(proposal[1]), 0, features.shape[3]).long()
        start_z = torch.clamp(torch.round(proposal[2]), 0, features.shape[4]).long()
        end_x = torch.clamp(torch.round(proposal[3]), start_x + 1, features.shape[2]).long()
        end_y = torch.clamp(torch.round(proposal[4]), start_y + 1, features.shape[3]).long()
        end_z = torch.clamp(torch.round(proposal[5]), start_z + 1, features.shape[4]).long()

        region = features[..., start_x:end_x, start_y:end_y, start_z:end_z]
        region = F.interpolate(region, size=output_size, mode="trilinear", align_corners=False)
        pre_output.append(region)

    output = torch.cat(pre_output, dim=0)

    return output


class ROIHead3D(nn.Module):
    def __init__(self, mode, n_class=7, output_size=[4, 4, 4], downsample_rate=16):
        """
        init:
        - mode: "train" or "val"
        - n_class: 7
        - output_size: [4, 4, 4]
        - downsample_rate: 16
        """
        super(ROIHead3D, self).__init__()
        self.mode = mode
        self.n_class = n_class
        self.output_size = output_size
        self.downsample_rate = downsample_rate

        self.fcs = nn.Sequential(nn.Linear(256 * 4 * 4 * 4, 4096), nn.ReLU(), nn.Linear(4096, 4096), nn.ReLU())

        self.cls_layer = nn.Linear(4096, n_class)
        self.reg_layer = nn.Linear(4096, n_class * 6)
        self.softmax = nn.Softmax(dim=-1)

        # 初始化卷積層的權重和偏差
        self._initialize_weights()

    def forward(self, x, proposals, gt_box):
        # TODO: 先從2048個proposals選128再align?
        # """
        # 　　前面讲过，RPN会产生大约2000个RoIs，这2000个RoIs不是都拿去训练，而是利用ProposalTargetCreator 选择128个RoIs用以训练。选择的规则如下：

        # 　　（1）RoIs和gt_bboxes 的IoU大于0.5的，选择一些（比如32个）

        # 　　（2）选择 RoIs和gt_bboxes的IoU小于等于0（或者0.1）的选择一些（比如 128-32=96个）作为负样本

        # 　　（3）为了便于训练，对选择出的128个RoIs，还对他们的gt_roi_loc 进行标准化处理（减去均值除以标准差）

        # 　　（4）对于分类问题,直接利用交叉熵损失. 而对于位置的回归损失,一样采用Smooth_L1Loss, 只不过只对正样本计算损失.而且是只对正样本中的这个类别4个参数计算损失。
        # """

        # 訓練分支
        if self.mode == "train":
            keep_index, roi_cls_labels, pos_index, roi_pos_box = create_anchor_target(
                proposals, gt_box, pos_ratio=0.25, n_sample=128, n_class=self.n_class
            )
            print(keep_index.size(), roi_cls_labels.size(), pos_index.size(), roi_pos_box.size())
            # torch.Size([128]) torch.Size([128, 7]) torch.Size([32]) torch.Size([32, 6])

            # 保留128個
            all_proposals = proposals[keep_index]
            pos_proposals = proposals[pos_index]

        # ROI align
        rois = self.roi_align_3d(x, all_proposals, self.output_size, self.downsample_rate)
        rois = rois.view(rois.size(0), -1)
        rois = self.fcs(rois)
        cls_preds = self.cls_layer(rois)  # [128, n_class]
        cls_preds = self.softmax(cls_preds)
        reg_preds = rearrange(self.reg_layer(rois), "B (N P) -> B N P", N=self.n_class, P=6)  # [128, 42] => [128, 7, 6]

        # 座標加上回歸並限制邊界
        proposals_shift = pos_proposals.clone()  # 創建錨點的副本
        # 使用argmax找出每個框對應的類別index
        cls_indices = torch.argmax(roi_cls_labels[:len(pos_index)], dim=1)
        # 使用這些index從reg_preds中選取對應的偏移
        offsets = reg_preds[torch.arange(32), cls_indices]
        proposals_shifted = proposals_shift + offsets
        proposals_shifted = proposals_shifted.clamp(min=0, max=256)
        roi_reg_shift = get_reg_shift(proposals_shifted, roi_pos_box)

        roi_class_loss, roi_bbox_loss = compute_loss(cls_preds, roi_cls_labels, offsets, roi_reg_shift)
        print("loss", roi_class_loss.item(), roi_bbox_loss.item())
        # NMS again? 過濾信心過小?

        return cls_preds, reg_preds, roi_class_loss, roi_bbox_loss

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def roi_align_3d(self, features, proposals, output_size=[4, 4, 4], downsample_rate=16.0):
        """
        Args:
            features (Tensor[N, C, H, W, D]): input feature map.
            proposals (Tensor[K, 6]): bounding boxes. First column is the index of the feature map,
                followed by 3D coordinates (x1, y1, z1, x2, y2, z2).
            output_size (tuple): size of the output after the cropping is performed, as (H, W, D).
            downsample_rate (float): downsampleing rate of the feature map.
        Returns:
            output (Tensor[K, C, H, W, D]): The cropped and resized RoI Align feature maps.
        TODO : for loop是否可用grid_sample 加速?
        """
        proposals = proposals.float()
        proposals /= downsample_rate

        pre_output = []
        for proposal in proposals:
            start_x = torch.clamp(torch.round(proposal[0]), 0, features.shape[2]).long()
            start_y = torch.clamp(torch.round(proposal[1]), 0, features.shape[3]).long()
            start_z = torch.clamp(torch.round(proposal[2]), 0, features.shape[4]).long()
            end_x = torch.clamp(torch.round(proposal[3]), start_x + 1, features.shape[2]).long()
            end_y = torch.clamp(torch.round(proposal[4]), start_y + 1, features.shape[3]).long()
            end_z = torch.clamp(torch.round(proposal[5]), start_z + 1, features.shape[4]).long()

            region = features[..., start_x:end_x, start_y:end_y, start_z:end_z]
            region = F.interpolate(region, size=output_size, mode="trilinear", align_corners=False)
            pre_output.append(region)

        output = torch.cat(pre_output, dim=0)

        return output


# def iou_broadcast(boxes1, boxes2):
#     """
#     Compute the Intersection-Over-Union of two sets of boxes.
#     Boxes are expected to be in the format [x1, y1, z1, x2, y2, z2]
#     boxes1=[N,6], boxes2=[M,6], boxes2 is ground truth boxes
#     return shape = [N, M]
#     """
#     # Reshape boxes1 and boxes2 to allow broadcasting
#     boxes1 = boxes1.view(-1, 1, 6)
#     boxes2 = boxes2.view(1, -1, 6)
#     # Compute the coordinates of the intersection boxes
#     x1 = torch.max(boxes1[..., 0], boxes2[..., 0])  # 都是[36864]=9*16*16*16
#     y1 = torch.max(boxes1[..., 1], boxes2[..., 1])
#     z1 = torch.max(boxes1[..., 2], boxes2[..., 2])
#     x2 = torch.min(boxes1[..., 3], boxes2[..., 3])
#     y2 = torch.min(boxes1[..., 4], boxes2[..., 4])
#     z2 = torch.min(boxes1[..., 5], boxes2[..., 5])

#     # Compute the volume of the intersection boxes
#     intersection = torch.clamp(x2 - x1, min=0) * torch.clamp(y2 - y1, min=0) * torch.clamp(z2 - z1, min=0)

#     # Compute the volume of each box
#     vol1 = (boxes1[..., 3] - boxes1[..., 0]) * (boxes1[..., 4] - boxes1[..., 1]) * (boxes1[..., 5] - boxes1[..., 2])
#     vol2 = (boxes2[..., 3] - boxes2[..., 0]) * (boxes2[..., 4] - boxes2[..., 1]) * (boxes2[..., 5] - boxes2[..., 2])
#     # Compute the Intersection-Over-Union
#     iou = intersection / (vol1 + vol2 - intersection)

#     return iou


# def select_samples(anchors, gt_boxes, pos_iou_threshold=0.7, neg_iou_threshold=0.3, num_samples=256, pos_ratio=0.5):
#     """
#     anchors = [N, 6]
#     gt_boxes = [M, 6]
#     樣本的數量不超過 num_samples 的 pos_ratio
#     """
#     # Compute IoU between anchors and gt_boxes
#     iou = iou_broadcast(anchors, gt_boxes)

#     # Initialize labels with -1
#     labels = torch.full((anchors.shape[0],), -1, dtype=torch.long, device=anchors.device)

#     # Assign positive labels
#     pos_mask = iou.max(axis=1).values >= pos_iou_threshold
#     labels[pos_mask] = 1

#     # Assign negative labels
#     neg_mask = iou.max(axis=1).values < neg_iou_threshold
#     labels[neg_mask] = 0

#     # Ensure that we have `num_samples` samples
#     num_pos = int(pos_ratio * num_samples)
#     pos_indices = torch.where(labels == 1)[0]
#     if len(pos_indices) > num_pos:
#         disable_indices = torch.randperm(len(pos_indices))[: len(pos_indices) - num_pos]
#         labels[pos_indices[disable_indices]] = -1

#     num_neg = num_samples - torch.sum(labels == 1)
#     neg_indices = torch.where(labels == 0)[0]
#     if len(neg_indices) > num_neg:
#         disable_indices = torch.randperm(len(neg_indices))[: len(neg_indices) - num_neg]
#         labels[neg_indices[disable_indices]] = -1

#     return labels


# # 假設我們有 4 個錨點框和 2 個真實邊界框
# anchors = torch.tensor(
#     [[0, 0, 0, 1, 1, 1], [0.5, 0.5, 0.5, 1.5, 1.5, 1.5], [1, 1, 1, 2, 2, 2], [1.5, 1.5, 1.5, 2.5, 2.5, 2.5]]
# ).repeat(100,1)

# gt_boxes = torch.tensor([[0, 0, 0, 1, 1, 1], [1, 1, 1, 2, 2, 2]])

# # 計算 IoU 並選取正負樣本
# labels = select_samples(anchors, gt_boxes)

# print(labels)

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.randn(1, 256, 16, 16, 16).cuda()
    proposals = (
        torch.tensor([[50, 50, 50, 60, 60, 60], [60, 60, 60, 70, 70, 70]]).cuda().repeat(1024, 1)
    )  # example proposals
    gt_box = torch.tensor([[52, 52, 52, 60, 60, 60]]).to(device)
    roi = ROIHead3D("train").to(device)
    ans = roi(x, proposals, gt_box)
    exit()

    print(proposals.size())
    output = roi_align_3d(x, proposals)
    print(output.size())
