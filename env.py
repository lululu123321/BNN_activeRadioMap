import os
import copy
import numpy as np
from itertools import product
from classes import PRMController, Obstacle, Utils
from classes.Gaussian2D import Gaussian2D
from matplotlib import pyplot as plt
from parameters import ADAPTIVE_AREA
from PIL import Image
import torch
import torch.nn.functional as F
import random
from nerual_ipp import NeuralNetIPP


class Env():
    def __init__(self, sample_size=500, k_size=10, start=None, destination=None, budget_range=None, save_image=False, seed=None,
                 obstacle_path=None, ground_truth_path=None, tx_path=None, max_step=80, map_size=64):
        self.sample_size = sample_size
        self.k_size = k_size
        self.budget_range = budget_range
        self.seed = seed
        self.budget = np.random.uniform(*self.budget_range)
        
        # Get Map
        self.obstacle_path = obstacle_path
        self.groundtruth_path = ground_truth_path
        self.tx_path = tx_path
        self.map_size = map_size
        self.obstacle = self.get_obstacles()
        self.tx_map = self.get_tx_map()
        self.ground_truth = self.get_ground_truth()

        # Generate PRM
        self.start = np.array([start]) if start is not None else self.sample_free_position()
        self.destination = np.array([destination]) if destination is not None else self.sample_free_position()
        self.prm = PRMController(self.sample_size, [], self.start, self.destination, self.budget_range, self.k_size, self.map_size)
        self.budget = np.random.uniform(*self.budget_range)
        self.node_coords, self.graph = self.prm.runPRM(saveImage=False, seed=seed)
        
        # underlying distribution
        self.underlying_distribution = None
        self.high_info_area = None

        # GP
        self.gp_ipp = None
        self.node_info, self.node_std = None, None
        self.node_info0, self.node_std0, self.budget0 = copy.deepcopy((self.node_info, self.node_std,self.budget))
        self.RMSE = None
        self.cov_trace = None
        
        # start point
        self.current_node_index = 1
        self.sample = self.start
        self.dist_residual = 0
        self.route = []

        self.save_image = save_image
        self.frame_files = []

    def sample_free_position(self):
        """
        在 obstacle_map 中采样一个非障碍物区域的位置，返回归一化坐标 [x, y]，在 [0,1] 范围内。
        """
        obstacle_map = self.obstacle  # shape: (H, W)，0-free, 1-block
        h, w = obstacle_map.shape

        max_attempts = 1000
        for _ in range(max_attempts):
            x_norm = np.random.rand()
            y_norm = np.random.rand()

            # 坐标变换，注意 y轴翻转
            x_pix = int(np.floor(x_norm * w))
            y_pix = int(np.floor((1.0 - y_norm) * h))  # origin='upper' 映射

            if obstacle_map[y_pix, x_pix] == 0:
                return np.array([x_norm, y_norm])

        raise RuntimeError("无法在非障碍区域中采样到起点/终点")

    def get_ground_truth(self):
        if self.groundtruth_path is None:
            raise ValueError("groundtruth_path is not provided.")
        img = Image.open(self.groundtruth_path).convert("L").resize((self.map_size, self.map_size), Image.BICUBIC)
        gt_ds = np.array(img).astype(np.float32) / 255.0  # normalize to [0, 1]
        return gt_ds
    
    def get_obstacles(self):
        if self.obstacle_path is None:
            raise ValueError("obstacle_path is not provided.")
        obst_ds = np.array(Image.open(self.obstacle_path).convert("L").resize((self.map_size, self.map_size), Image.BICUBIC))
        thresh_val = int(0.3 * 255)
        obstacle_map = (obst_ds >= thresh_val).astype(np.uint8) * 255
        obstacle_map = np.clip(obstacle_map, 0, 255)
        obstacle_map = np.array(obstacle_map, dtype=np.uint8)
        obstacle_map = np.where(obstacle_map == 255, 1, 0)
        return obstacle_map

    def get_tx_map(self):
        if self.tx_path is None:
            raise ValueError("tx_path is not provided.")
        x = np.array(Image.open(self.tx_path).convert("L"))
        tx_tensor = torch.tensor(x, dtype=torch.float32).unsqueeze(0).unsqueeze(0) / 255.0
        pool_k = tx_tensor.shape[-1] // self.map_size
        tx_map = (F.max_pool2d(tx_tensor, kernel_size=pool_k) * 255.0).squeeze().byte().numpy()
        return tx_map
    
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
    
    def query_groundtruth(self, position):
        """
        position: [x, y]，已归一化到 [0,1]
        返回: ground_truth 图像中对应像素的值（shape=(1,) 数组）
        """
        H, W = self.ground_truth.shape
        x, y = self.pos_to_pixel(position, H, W)
        return np.array([ self.ground_truth[y, x] ])
    
    def reset(self, seed=None):
        if seed:
            np.random.seed(seed)
        else:
            np.random.seed(self.seed)

        # underlying distribution
        self.underlying_distribution = Gaussian2D()
        self.ground_truth = self.get_ground_truth()

        # initialize gp
        self.gp_ipp = NeuralNetIPP(self.obstacle*255, self.tx_map, self.ground_truth, device="cuda", node_coords=self.node_coords)
        self.gp_ipp.update_gp()
        self.high_info_area = self.gp_ipp.get_high_info_area() if ADAPTIVE_AREA else None
        self.node_info, self.node_std = self.gp_ipp.update_node()
        
        # initialize evaluations
        self.RMSE = self.gp_ipp.evaluate_RMSE(self.ground_truth)
        self.cov_trace = self.gp_ipp.evaluate_cov_trace(self.high_info_area)
        self.cov_trace0 = self.cov_trace

        # save initial state
        self.node_info0, self.node_std0, self.budget = copy.deepcopy((self.node_info, self.node_std,self.budget0))

        # start point
        self.current_node_index = 1
        self.sample = self.start
        self.dist_residual = 0
        self.route = []
        np.random.seed(None)

        return self.node_coords, self.graph, self.node_info, self.node_std, self.budget

    def step(self, next_node_index, sample_length, measurement=True):
        dist = np.linalg.norm(self.node_coords[self.current_node_index] - self.node_coords[next_node_index])
        remain_length = dist
        next_length = sample_length - self.dist_residual
        reward = 0
        done = True if next_node_index == 0 else False
        no_sample = True
        # 目前是0-1连续的，
        while remain_length > next_length:
            if no_sample:
                self.sample = (self.node_coords[next_node_index] - self.node_coords[
                    self.current_node_index]) * next_length / dist + self.node_coords[self.current_node_index]
            else:
                self.sample = (self.node_coords[next_node_index] - self.node_coords[
                    self.current_node_index]) * next_length / dist + self.sample
                   
            if measurement:
                observed_value = self.query_groundtruth(self.sample)
            else:
                observed_value = np.array([0])

            self.gp_ipp.add_observed_point(self.sample, observed_value)

            remain_length -= next_length
            next_length = sample_length
            no_sample = False

        self.gp_ipp.update_gp()
        self.node_info, self.node_std = self.gp_ipp.update_node()

        if measurement:
            self.high_info_area = self.gp_ipp.get_high_info_area() if ADAPTIVE_AREA else None

            RMSE = self.gp_ipp.evaluate_RMSE(self.ground_truth)
            self.RMSE = RMSE
        cov_trace = self.gp_ipp.evaluate_cov_trace(self.high_info_area)

        if next_node_index in self.route[:]:
            reward += -0.2

        elif self.cov_trace > cov_trace:
            reward += (self.cov_trace - cov_trace) / self.cov_trace
        self.cov_trace = cov_trace

        if done:
            reward -= cov_trace/900

        self.dist_residual = self.dist_residual + remain_length if no_sample else remain_length
        self.budget -= dist
        self.current_node_index = next_node_index
        self.route.append(next_node_index)
        assert self.budget >= 0  # Dijsktra filter
        # self.gp_ipp.visualize("unet_input_output.png")
        return reward, done, self.node_info, self.node_std, self.budget

    def plot(self, step, path, testID=0):
        plt.switch_backend('agg')
        unet_img_path = '{}/{}_step{}.png'.format(path, testID, step)
        os.makedirs(os.path.dirname(unet_img_path), exist_ok=True)
        self.gp_ipp.visualize(unet_img_path)
        self.frame_files.append(unet_img_path)


if __name__=='__main__':
    groundtruth_path = "/home/luvenn/RL_path/Dataset/gain/IRT2/666_1.png"
    obstacle_path = "/home/luvenn/RL_path/Dataset/png/buildings_complete/666.png"
    tx_path = "/home/luvenn/RL_path/Dataset/png/antennas/666_1.png"
    env = Env(sample_size=100, budget_range=(7.999,8), save_image=True, ground_truth_path=groundtruth_path,
              obstacle_path=obstacle_path, tx_path=tx_path, max_step=80, map_size=64)
    nodes, graph, info, std, budget = env.reset()
    # env.prm.visualize_prm("prm_graph.png", show_plot=False)
    print(nodes)
    print(len(nodes))
    print(len(graph))
    # print(graph)
    sample_length = 0.001
    # env.gp_ipp.visualize("unet_input_output.png")
    for _ in range(10):
        # ✅ 获取当前节点 ID
        current_idx = env.current_node_index
        print(f"Current Node Index: {current_idx}")

        # ✅ 获取邻接节点
        neighbors = list(env.graph[str(current_idx)].keys())
        print(f"Neighbors of Node {current_idx}: {neighbors}")

        if not neighbors:
            print("⚠️ No available neighbors. Terminating path.")
            break

        # ✅ 随机选择一个邻居节点作为下一个动作
        next_node_index = int(random.choice(neighbors))
        print(f"Next Node Index: {next_node_index}")

        reward, done, node_info, node_std, budget = env.step(next_node_index, sample_length)
        print(f"Step taken from {current_idx} to {next_node_index}")
        print(f"Reward: {reward}, Done: {done}, Remaining Budget: {budget:.4f}")
        print(f"Updated RMSE: {env.RMSE:.4f}")

        if done:
            print("✅ Trajectory complete or budget exhausted.")
            break

    env.gp_ipp.visualize("unet_input_output.png")

