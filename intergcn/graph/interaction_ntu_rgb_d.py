import numpy as np

from . import tools

# 单人 25 节点
NUM_POINT = 25
NUM_PERSON = 2
NUM_NODE = NUM_POINT * NUM_PERSON  # 50

# NTU RGB+D skeleton edges in one-based joint indices.
inward_ori_index = [(1, 2), (2, 21), (3, 21), (4, 3), (5, 21), (6, 5), (7, 6),
                    (8, 7), (9, 21), (10, 9), (11, 10), (12, 11), (13, 1),
                    (14, 13), (15, 14), (16, 15), (17, 1), (18, 17), (19, 18),
                    (20, 19), (22, 23), (23, 8), (24, 25), (25, 12)]
inward_25 = [(i - 1, j - 1) for (i, j) in inward_ori_index]
outward_25 = [(j, i) for (i, j) in inward_25]
neighbor_25 = inward_25 + outward_25

class Graph:
    """
    双人 NTU 图:
    - 节点: 50 (人1: 0..24, 人2: 25..49)
    - 骨架边: 两个人各自一份 25 节点 spatial graph
    - 人际边: 全连接 (0..24) <-> (25..49)
    - A: (K,V,V) 采用 tools.get_spatial_graph 生成每个人的 spatial 子集，然后合并到 50 节点。
    """
    def __init__(self, labeling_mode='spatial', inter_connect='full'):
        self.num_node = NUM_NODE
        self.num_point = NUM_POINT
        self.num_person = NUM_PERSON
        self.inter_connect = inter_connect
        self.A = self.get_adjacency_matrix(labeling_mode)

    def get_adjacency_matrix(self, labeling_mode='spatial'):
        if labeling_mode != 'spatial':
            raise ValueError("Only spatial is supported for now")

        # 单人 spatial 图: (K,25,25) 通常 K=3
        A1 = tools.get_spatial_graph(NUM_POINT, [(i, i) for i in range(NUM_POINT)], inward_25, outward_25)
        K = A1.shape[0]

        # 初始化双人图: (K,50,50)
        A = np.zeros((K, NUM_NODE, NUM_NODE), dtype=np.float32)

        # 拷贝人1
        A[:, 0:NUM_POINT, 0:NUM_POINT] = A1
        # 拷贝人2（偏移 +25）
        A[:, NUM_POINT:NUM_NODE, NUM_POINT:NUM_NODE] = A1

        # 添加人际边到所有子集中
        # - full: 全连接 (25x25)
        # - pair: 一对一同名关节连接 (25条)
        # - none: 不加人际边
        if self.inter_connect == 'full':
            for i in range(NUM_POINT):
                for j in range(NUM_POINT, NUM_NODE):
                    A[:, i, j] = 1
                    A[:, j, i] = 1
        elif self.inter_connect in {'pair', 'one2one', 'same_joint'}:
            for i in range(NUM_POINT):
                j = i + NUM_POINT
                A[:, i, j] = 1
                A[:, j, i] = 1
        elif self.inter_connect == 'none':
            pass
        else:
            raise ValueError(f"Unknown inter_connect={self.inter_connect}")

        # Normalize each completed two-person partition once.
        for k in range(K):
            A[k] = tools.normalize_adjacency(A[k])

        return A
