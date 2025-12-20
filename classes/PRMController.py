import copy
from collections import defaultdict
import sys
import math
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Rectangle
import numpy as np
from sklearn.neighbors import NearestNeighbors
import shapely.geometry
import argparse

from .Graph import Graph, dijkstra, to_array
from .Utils import Utils


class PRMController:
    def __init__(self, sample_size, allObs, start, destination, budget_range, k_size, map_size):
        self.sample_size = sample_size
        self.node_coords = np.array([])
        self.allObs = allObs
        self.start = np.array(start)
        self.destination = np.array(destination)
        self.graph = Graph()
        self.utils = Utils()
        self.k_size = k_size
        self.dijkstra_dist = []
        self.dijkstra_prev = []
        self.map_size = int(map_size)

    def runPRM(self, seed=None, saveImage=False):
        if saveImage:
            utils = Utils()
            utils.drawMap(self.allObs, self.start, self.destination)
        if seed is not None:
            np.random.seed(seed)

        # Generate n random samples called milestones
        self.genCoords()

        # Check if milestones are collision free
        self.checkIfCollisonFree()

        # Link each milestone to k nearest neighbours.
        # Retain collision free links as local paths.
        self.findNearestNeighbour(k=self.k_size, save_image=saveImage)
        self.calcAllPathCost()
        # Search for shortest path from start to end node - Using Dijksta's shortest path alg
        # self.shortestPath()

        # if saveImage:
        #     self.plotPoints(self.collisionFreePoints)

        return self.collisionFreePoints, self.graph.edges

    def genCoords(self):
        M = self.map_size
        step = 1.0 / (M - 1)
        total_cells = M * M

        # 原始连续坐标
        orig_start = self.start.copy().reshape(1,2)
        orig_dest  = self.destination.copy().reshape(1,2)

        # 量化到格子索引（仅做排除采样用）
        start_idx = np.round(orig_start * (M-1)).astype(int)[0]   # e.g. [i,j]
        dest_idx  = np.round(orig_dest  * (M-1)).astype(int)[0]

        # 确保两个索引不相同：如果相同，就把 destination 在水平方向平移一个格子
        if np.array_equal(start_idx, dest_idx):
            if dest_idx[1] < M-1:
                dest_idx[1] += 1
            else:
                dest_idx[1] -= 1

        # 转回连浮点坐标，作为最终的 start/destination
        self.start       = (start_idx / (M-1)).reshape(1,2)
        self.destination = (dest_idx  / (M-1)).reshape(1,2)

        # 构建要排除的格子编号集合
        forbidden = {
            start_idx[0]*M + start_idx[1],
            dest_idx[0]*M  + dest_idx[1]
        }

        # 从剩余格子里无放回采样
        all_idx       = np.arange(total_cells)
        available_idx = np.setdiff1d(all_idx, list(forbidden))
        flat_idx      = np.random.choice(available_idx, size=self.sample_size, replace=False)

        # 拆成 (row, col) 并还原到 [0,1]
        rows = flat_idx // M
        cols = flat_idx % M
        rand_coords = np.stack([rows, cols], axis=1) * step  # shape=(sample_size,2)

        # 最后拼接：先 destination，再 start，再随机点
        self.node_coords = np.vstack((self.destination, self.start, rand_coords))

    def checkIfCollisonFree(self):
        collision = False
        self.collisionFreePoints = np.array([])
        for point in self.node_coords:
            collision = self.checkPointCollision(point)
            if(not collision):
                if(self.collisionFreePoints.size == 0):
                    self.collisionFreePoints = point
                else:
                    self.collisionFreePoints = np.vstack(
                        [self.collisionFreePoints, point])


    def findNearestNeighbour(self, k, save_image):
        X = self.collisionFreePoints
        knn = NearestNeighbors(n_neighbors=k)
        knn.fit(X)
        distances, indices = knn.kneighbors(X)
        self.collisionFreePaths = np.empty((1, 2), int)

        for i, p in enumerate(X):
            # Ignoring nearest neighbour - nearest neighbour is the point itself
            for j, neighbour in enumerate(X[indices[i][:]]):
                start_line = p
                end_line = neighbour
                if(not self.checkPointCollision(start_line) and not self.checkPointCollision(end_line)):
                    if(not self.checkLineCollision(start_line, end_line)):
                        self.collisionFreePaths = np.concatenate(
                            (self.collisionFreePaths, p.reshape(1, 2), neighbour.reshape(1, 2)), axis=0)

                        a = str(self.findNodeIndex(p))
                        b = str(self.findNodeIndex(neighbour))
                        self.graph.add_node(a)
                        self.graph.add_edge(a, b, distances[i, j])

    def calcAllPathCost(self):
        for coord in self.collisionFreePoints:
            startNode = str(self.findNodeIndex(coord))
            dist, prev = dijkstra(self.graph, startNode)
            self.dijkstra_dist.append(dist)
            self.dijkstra_prev.append(prev)

    def calcDistance(self, current, destination):
        startNode = str(self.findNodeIndex(current))
        endNode = str(self.findNodeIndex(destination))
        if startNode == endNode:
            return 0
        pathToEnd = to_array(self.dijkstra_prev[int(startNode)], endNode)
        if len(pathToEnd) <= 1: # not expand this node
            return 1000

        distance = self.dijkstra_dist[int(startNode)][endNode]
        distance = 0 if distance is None else distance
        return distance

    def shortestPath(self, current, destination):
        self.startNode = str(self.findNodeIndex(current))
        self.endNode = str(self.findNodeIndex(destination))
        if self.startNode == self.endNode:
            return 0
        dist, prev = dijkstra(self.graph, self.startNode)

        pathToEnd = to_array(prev, self.endNode)

        if len(pathToEnd) <= 1: # not expand this node
            return 1000

        # pointsToEnd = [str(self.findPointsFromNode(path)) for path in pathToEnd]
        distance = dist[self.endNode]
        # print("****Output****")
        #
        # print("The quickest path from {} to {} is: \n {} \n with a distance of {}".format(
        #     self.collisionFreePoints[int(self.startNode)],
        #     self.collisionFreePoints[int(self.endNode)],
        #     " \n ".join(pointsToEnd),
        #     str(distance)))
        distance = 0 if distance is None else distance
        return distance

    def checkLineCollision(self, start_line, end_line):
        collision = False
        line = shapely.geometry.LineString([start_line, end_line])
        for obs in self.allObs:
            if(self.utils.isWall(obs)):
                uniqueCords = np.unique(obs.allCords, axis=0)
                wall = shapely.geometry.LineString(
                    uniqueCords)
                if(line.intersection(wall)):
                    collision = True
            else:
                obstacleShape = shapely.geometry.Polygon(
                    obs.allCords)
                collision = line.intersects(obstacleShape)
            if(collision):
                return True
        return False

    def findNodeIndex(self, p):
        # return np.where((self.collisionFreePoints == p).all(axis=1))[0][0]
        # print(np.linalg.norm(self.collisionFreePoints - p, axis=1))
        return np.where(np.linalg.norm(self.collisionFreePoints - p, axis=1) < 1e-5)[0][0]

    def findPointsFromNode(self, n):
        return self.collisionFreePoints[int(n)]

    def plotPoints(self, points):
        x = [item[0] for item in points]
        y = [item[1] for item in points]
        # plt.scatter(x, y, c=info, cmap='Blues', s=5, zorder=10)
        plt.scatter(x,y)
        plt.colorbar()

    def checkCollision(self, obs, point):
        p_x = point[0]
        p_y = point[1]
        if(obs.bottomLeft[0] <= p_x <= obs.bottomRight[0] and obs.bottomLeft[1] <= p_y <= obs.topLeft[1]):
            return True
        else:
            return False

    def checkPointCollision(self, point):
        for obs in self.allObs:
            collision = self.checkCollision(obs, point)
            if(collision):
                return True
        return False
    
    def visualize_prm(self, save_path="prm_graph.png", show_plot=False):
        """
        可视化PRM图，保存到文件或直接显示。
        """
        plt.figure(figsize=(8,8))
        plt.title("Probabilistic Roadmap (PRM)")
        
        # 画所有节点
        points = self.collisionFreePoints
        x = points[:,0]
        y = points[:,1]
        plt.scatter(x, y, c='blue', s=10, label="Nodes", zorder=2)

        # 画所有边
        for node, neighbors in self.graph.edges.items():
            node_idx = int(node)
            node_point = points[node_idx]
            for neighbor, _ in neighbors.items():
                neighbor_idx = int(neighbor)
                neighbor_point = points[neighbor_idx]
                plt.plot(
                    [node_point[0], neighbor_point[0]],
                    [node_point[1], neighbor_point[1]],
                    color="gray", linewidth=0.5, zorder=1
                )

        # 高亮起点终点
        plt.scatter(self.start[0,0], self.start[0,1], c='green', s=50, marker='*', label="Start", zorder=3)
        plt.scatter(self.destination[0,0], self.destination[0,1], c='red', s=50, marker='*', label="Destination", zorder=3)

        plt.legend()
        plt.xlim(0,1)
        plt.ylim(0,1)
        plt.gca().set_aspect('equal')

        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        if show_plot:
            plt.show()
        plt.close()


