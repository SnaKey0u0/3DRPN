from RPN3D_copy_3 import RPN3D
from ROIHEAD import ROIHead3D
import torch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

rpn = RPN3D("train").to(device)
roi = ROIHead3D("train").to(device)
feature = torch.rand(1, 256, 16, 16, 16).to(device)
gt_box = torch.tensor([[52, 52, 52, 60, 60, 60]]).to(device)

proposals, rpn_cls_loss, rpn_reg_loss = rpn(feature, gt_box)
print("RPN loss", rpn_cls_loss.item(), rpn_reg_loss.item())

cls_preds, reg_preds, roi_class_loss, roi_bbox_loss = roi(feature, proposals, gt_box)
print("ROI loss", roi_class_loss.item(), roi_bbox_loss.item())