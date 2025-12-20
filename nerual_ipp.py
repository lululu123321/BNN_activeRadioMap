import torch
import torch.nn.functional as F
import numpy as np
from UNet import UNet 
import matplotlib.pyplot as plt

class NeuralNetIPP:
    def __init__(self, obstacle_map, tx_map, groundtruth_map, device="cuda", node_coords=None):
        self.device = device
        self.Unet = UNet(n_channels=2, n_classes=1, base=36, dropout_p=0.15)
        self.model_path = "/mnt/DataFile/Luwenlihan/RL_Path/model_RM_64_BNN_noTX/epoch100_valloss-5.128464.pt"
        self.Unet.load_state_dict(torch.load(self.model_path, map_location="cpu"))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.Unet = torch.compile(self.Unet)
        self.Unet.to(self.device).eval()
        self.obstacle_map = torch.tensor(obstacle_map, dtype=torch.float32).unsqueeze(0).to(device) / 255.0
        self.tx_map = torch.tensor(tx_map, dtype=torch.float32).unsqueeze(0).to(device) / 255.0
        self.observation_map = torch.zeros_like(self.obstacle_map).to(device)
        self.node_coords = node_coords
        self.ground_truth = groundtruth_map

    def pos_to_pixel(self, position, height, width):
        """
        position: 长度为2的列表/数组，元素在[0,1]区间
        height, width: 图像的高、宽（像素数）
        返回: (x_idx, y_idx)，都是 int，保证 0 <= x < width, 0 <= y < height
        """
        # 先按比例放大到 [0, width) 和 [0, height)，然后 floor，再 clip
        x = int(np.floor(position[0] * width))
        y = int(np.floor((1.0 - position[1]) * height))  # y 轴翻转
        # 最后 clip，防止越界
        x = np.clip(x, 0, width - 1)
        y = np.clip(y, 0, height - 1)
        return x, y

    def add_observed_point(self, position, value):
        # observation_map 假设 shape = (1, H, W)
        H, W = self.observation_map.shape[-2:]
        x, y = self.pos_to_pixel(position, H, W)

        # 将可能的 ndarray/torch.Tensor 转成 float
        if isinstance(value, np.ndarray):
            v = float(value[0])
        elif isinstance(value, torch.Tensor):
            v = float(value.item())
        else:
            v = float(value)

        self.observation_map[0, y, x] = v

    def update_gp(self):
        self.Unet.train()
        preds_mc = []
        sigmas_mc = []
        self.last_input = torch.cat([
            self.obstacle_map,
            self.observation_map
        ], dim=0).unsqueeze(0).to(self.device)
        with torch.no_grad():
            for _ in range(10):
                pred, sigma = self.Unet(self.last_input)
                preds_mc.append(pred)
                sigmas_mc.append(sigma)
            preds_mc = torch.stack(preds_mc, dim=0) 
            sigmas_mc = torch.stack(sigmas_mc, dim=0)
            self.Unet.eval()
            # 计算均值和方差
            self.pred = torch.mean(preds_mc, dim=0)
            self.unc = torch.var(preds_mc, dim=0) + torch.mean(sigmas_mc, dim=0) # epistemic + aleatoric

    def update_node(self):
        """
        提供 node_coords，返回这些点的预测值和不确定度。
        """
        pred_np = self.pred.squeeze().cpu().numpy()  # (H, W)
        unc_np  = self.unc.squeeze().cpu().numpy()
        h, w = pred_np.shape

        xs = (self.node_coords[:, 0] * w).astype(int)
        ys = ((1.0 - self.node_coords[:, 1]) * h).astype(int)  # 注意坐标方向一致性

        # 防止越界
        xs = np.clip(xs, 0, w - 1)
        ys = np.clip(ys, 0, h - 1)

        y_pred = pred_np[ys, xs].reshape(-1, 1)
        std = unc_np[ys, xs].reshape(-1)
        # print(f"node_info.shape: {y_pred.shape}, node_std.shape: {std.shape}")
        return y_pred, std

    def evaluate_RMSE(self, ground_truth):
        pred = self.pred.squeeze().cpu().numpy()
        return np.sqrt(np.mean((pred - ground_truth)**2))

    def evaluate_cov_trace(self, mask=None):
        """
        在mask区域内，累加未观测点的不确定性。
        """
        unc = self.unc.squeeze().cpu().numpy()  # 预测的不确定性 (H, W)
        obs = self.observation_map.squeeze().cpu().numpy()  # 当前观测 (H, W)
        obs_mask = obs > 0  # 已观测过的地方

        if mask is not None:
            h, w = unc.shape
            epsilon = 1e-8
            ys = (mask[:, 1] * (h - epsilon)).astype(int)
            xs = (mask[:, 0] * (w - epsilon)).astype(int)

            # 只挑出 mask里面的点
            selected_unc = unc[ys, xs]
            selected_obs_mask = obs_mask[ys, xs]

            # 只在未观测的地方累加uncertainty
            return np.sum(selected_unc[~selected_obs_mask])
        else:
            # 如果没有mask，默认全图
            unc_masked = np.where(obs_mask, 0.0, unc)
            return np.sum(unc_masked)

    def get_high_info_area(self):
        """
        返回在非障碍区域内的 node_coords，归一化在 [0,1]。
        """
        obs = self.obstacle_map.squeeze().cpu().numpy()  # (H, W)
        h, w = obs.shape

        valid_nodes = []

        for pos in self.node_coords:
            x = int(np.floor(pos[0] * w))
            y = int(np.floor((1.0 - pos[1]) * h))  # 注意y轴方向翻转
            x = np.clip(x, 0, w - 1)
            y = np.clip(y, 0, h - 1)

            if obs[y, x] < 0.5:  # 非障碍
                valid_nodes.append(pos)

        return np.array(valid_nodes)


    def visualize(self, save_path: str = "unet_input_output.png"):
        # ---------- 1. 读取各类图 ----------
        last_in     = self.last_input.squeeze().cpu().numpy()   # (3, H, W)
        obstacle_im = last_in[0]                                # 障碍物
        obs_im      = last_in[1]                                # 观测(含轨迹)

        pred = self.pred.squeeze().cpu().numpy()
        unc  = self.unc.squeeze().cpu().numpy()
        gt   = self.ground_truth                                # (H, W)

        H, W = obstacle_im.shape

        # ---------- 2. 掩码 ----------
        obstacle_mask = obstacle_im > 0.5
        traj_mask     = (obs_im > 0.0) & (~obstacle_mask)

        obs_plot  = obs_im.copy()
        obs_plot[obstacle_mask] = np.nan            # 仅 mask 障碍

        pred_plot = pred.copy()
        unc_plot  = unc.copy()
        for mask in (obstacle_mask, traj_mask):     # mask 障碍 + 轨迹
            pred_plot[mask] = np.nan
            unc_plot[mask]  = np.nan

        # ---------- 3. 布局 2×3 ----------
        fig, axs = plt.subplots(2, 3, figsize=(18, 8))

        # [0,0] Obstacle Map + PRM Nodes
        ax = axs[0, 0]
        ax.imshow(obstacle_im, cmap='gray', origin='upper', extent=(0, 1, 1, 0))
        ax.set_title("Obstacle Map + PRM Nodes")
        ax.axis('off')

        # 叠加 PRM 节点
        nodes   = np.asarray(self.node_coords)
        xs_pix  = np.floor(nodes[:, 0] * (W - 1)).astype(int)
        ys_pix  = np.floor((1 - nodes[:, 1]) * (H - 1)).astype(int)
        xs_pix  = np.clip(xs_pix, 0, W - 1)
        ys_pix  = np.clip(ys_pix, 0, H - 1)

        obs_map = self.obstacle_map.squeeze().cpu().numpy()
        blocked = obs_map[ys_pix, xs_pix] > 0.5
        free_nd, block_nd = nodes[~blocked], nodes[blocked]

        ax.scatter(free_nd[:, 0], 1 - free_nd[:, 1],
                c='green', s=30, marker='o', edgecolors='black', label='free', zorder=3)
        ax.scatter(block_nd[:, 0], 1 - block_nd[:, 1],
                c='red', s=30, marker='x', label='blocked', zorder=3)

        destination, start = nodes[0], nodes[1]
        ax.scatter(destination[0], 1 - destination[1], c='blue',   marker='*', s=200, label='destination', zorder=4)
        ax.scatter(start[0],       1 - start[1],       c='orange', marker='*', s=200, label='start',       zorder=4)
        ax.legend(loc='upper right')

        # [0,1] Observation
        ax = axs[0, 1]
        im = ax.imshow(obs_plot, cmap='viridis', origin='upper')
        ax.set_title("Observation (obstacles masked)")
        ax.axis('off')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        # [0,2] Prediction
        ax = axs[0, 2]
        im = ax.imshow(pred_plot, cmap='viridis', origin='upper')
        ax.set_title("Prediction (masked)")
        ax.axis('off')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        # [1,0] Uncertainty
        ax = axs[1, 0]
        im = ax.imshow(unc_plot, cmap='viridis', origin='upper')
        ax.set_title("Uncertainty (masked)")
        ax.axis('off')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        # [1,1] Ground Truth
        ax = axs[1, 1]
        im = ax.imshow(gt, cmap='viridis', origin='upper')
        ax.set_title("Ground Truth")
        ax.axis('off')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        # [1,2] 空白
        axs[1, 2].axis('off')

        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
