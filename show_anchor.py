import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torch
import torch.nn as nn
import numpy as np
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
def generate_anchor_grid(sizes, ratios, feature_map_shape, device):
    """
    Generate a grid of anchor boxes with the specified sizes and ratios, for a
    feature map of the specified shape.
    """


    # Create a grid of points in the feature map
    grid_x, grid_y, grid_z = torch.meshgrid(
        torch.arange(feature_map_shape[0], device=device),
        torch.arange(feature_map_shape[1], device=device),
        torch.arange(feature_map_shape[2], device=device),
        indexing='ij'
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

# Generate the anchor grid
feature_map_shape = [16, 16, 16]
sizes = [8, 16, 32]
ratios = [0.5, 1, 2]
anchors = generate_anchor_grid(sizes, ratios, feature_map_shape, device)
print(anchors)
print("Anchors size: ", anchors.size(), anchors.device)

def draw_boxes(anchors, ax):
    anchors = anchors.detach().cpu()
    anchors = anchors.view(-1,6)
    print(anchors.size())
    for anchor in anchors:
        # 獲取錨點的座標
        x1, y1, z1, x2, y2, z2 = anchor

        # 創建一個矩形並添加到軸上
        rect = patches.Rectangle((x1, y1), x2-x1, y2-y1, linewidth=1, edgecolor='r', facecolor='none')
        gt = patches.Rectangle((50, 50), 10, 10, linewidth=1, edgecolor='b', facecolor='none')
        ax.add_patch(rect)
        ax.add_patch(gt)

# 選擇一個特定的z平面
z_plane = 0

# 獲取該平面上的錨點
anchors_on_plane = anchors[0, :, :, :, z_plane, :]
print(anchors_on_plane.size())




# 繪製9種形狀錨點
for i in range(anchors_on_plane.shape[0]):
    # 創建一個新的圖形和軸
    fig, ax = plt.subplots(1, figsize=(10, 10))

    # 設置軸的範圍
    ax.set_xlim(0, 256)
    ax.set_ylim(0, 256)
    draw_boxes(anchors_on_plane[i], ax)

    # 顯示圖形
    plt.savefig(f"{i}")
