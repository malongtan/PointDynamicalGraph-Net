import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from time import time
import numpy as np


def pc_normalize(pc):
    """
    :param pc: point cloud
    :return: normalized point cloud
    """
    l = pc.shape[0]
    centroid = np.mean(pc, axis=0)
    pc = pc - centroid
    m = np.max(np.sqrt(np.sum(pc ** 2, axis=1)))
    pc = pc / m
    return pc


def square_distance(src, dst):
    """
    Calculate Euclid distance between each two points.
    src^T * dst = xn * xm + yn * ym + zn * zm；
    sum(src^2, dim=-1) = xn*xn + yn*yn + zn*zn;
    sum(dst^2, dim=-1) = xm*xm + ym*ym + zm*zm;
    dist = (xn - xm)^2 + (yn - ym)^2 + (zn - zm)^2
         = sum(src**2,dim=-1)+sum(dst**2,dim=-1)-2*src^T*dst

    Input:
        src: source points, [B, N, C]
        dst: target points, [B, M, C]
    Output:
        dist: per-point square distance, [B, N, M]  B：批次大小，N：源点数量，M：目标点数量，值为每一对点之间的距离
    """
    B, N, _ = src.shape
    _, M, _ = dst.shape
    dist = -2 * torch.matmul(src, dst.permute(0, 2, 1))
    dist += torch.sum(src ** 2, -1).view(B, N, 1)
    dist += torch.sum(dst ** 2, -1).view(B, 1, M)
    return dist


def index_points(points, idx):
    """
    Input:
        points: input points data, [B, N, C]
        idx: sample index data, [B, S]
    Return:
        new_points:, indexed points data, [B, S, C]
    从输入的点云数据中根据给定的索引来获取子集
    """
    device = points.device
    B = points.shape[0]
    N = points.shape[1]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, dtype=torch.long).to(device).view(view_shape).repeat(repeat_shape)

    batch_indices = torch.clamp(batch_indices, 0, B - 1)    # 检查 batch_indices
    idx = torch.clamp(idx, 0, N - 1)        # 检查 idx

    new_points = points[batch_indices, idx, :]
    return new_points


def farthest_point_sample(xyz, npoint):
    """
    Input:
        xyz: pointcloud data, [B, N, 3]
        npoint: number of samples, 要采样的点数
    Return:
        centroids: sampled pointcloud index, [B, npoint]
    """
    device = xyz.device
    B, N, C = xyz.shape
    centroids = torch.zeros(B, npoint, dtype=torch.long).to(device)         # 存储采样点的索引
    distance = torch.ones(B, N).to(device) * 1e10                           # 每个点到最近采样点的距离
    farthest = torch.randint(0, N, (B,), dtype=torch.long).to(device)       # 随机选择初始采样点的索引，shape为（B,），即同一批次中的样本同时进行随机初始化
    batch_indices = torch.arange(B, dtype=torch.long).to(device)            # 从0到B-1的整数序列的一维张量，用来跟踪当前处理的批次
    for i in range(npoint):
        centroids[:, i] = farthest                                  # 当前的采样点的索引
        centroid = xyz[batch_indices, farthest, :].view(B, 1, 3)    # 当前的采样点的坐标
        dist = torch.sum((xyz - centroid) ** 2, -1)                 # 计算所有点到当前采样点的距离
        mask = dist < distance                                      # 标识哪些点的距离小于distance中对应的距离
        distance[mask] = dist[mask]                                 # 更新每个点到最近采样点的距离
        farthest = torch.max(distance, -1)[1]                       # 更新farthest为具有最大距离的点的索引，即选择距离当前的采样点最远的点作为新的采样点
    return centroids


def query_ball_point(radius, nsample, xyz, new_xyz):
    """
    Input:
        radius: local region radius
        nsample: max sample number in local region
        xyz: all points, [B, N, 3]
        new_xyz: query points, [B, S, 3]
    Return:
        group_idx: grouped points index, [B, S, nsample]
        # 每个查询点的最近nsample个相邻点的索引。
    """
    device = xyz.device
    B, N, C = xyz.shape
    _, S, _ = new_xyz.shape
    group_idx = torch.arange(N, dtype=torch.long).to(device).view(1, 1, N).repeat([B, S, 1])  # 存储所有S个点的邻域内nsample个点的索引
    sqrdists = square_distance(new_xyz, xyz)                                                  # 计算查询点和所有点两两之间的距离
    group_idx[sqrdists > radius ** 2] = N                                                     # 半径之外的点的索引设置为N
    group_idx = group_idx.sort(dim=-1)[0][:, :, :nsample]                                     # 距离所有S个查询点最近的nsample个点的索引
    group_first = group_idx[:, :, 0].view(B, S, 1).repeat([1, 1, nsample])                    # 存储所有可能点的索引
    mask = group_idx == N                                                        # group_idx中存在索引N，表示半径范围内每个足够的nsample个点
    group_idx[mask] = group_first[mask]                                          # 将group_idx中的索引N换为实际的索引
    return group_idx


def sample_and_group(npoint, radius, nsample, xyz, points, returnfps=False):
    """
    从输入的点云中对点进行采样，并为每个采样点收集一组局部相邻点
    Input:
        npoint: 要从输入点云中采样的点的数量
        radius: 局部区域的半径
        nsample:    局部相邻点的最大数量
        xyz: input points position data, [B, N, 3]
        points: input points data, [B, N, D]
    Return:
        new_xyz: sampled points position data, [B, npoint, nsample, 3]
        new_points: sampled points data, [B, npoint, nsample, 3+D]
    """
    B, N, C = xyz.shape
    S = npoint
    fps_idx = farthest_point_sample(xyz, npoint)  # [B, npoint, C] 采样出n个最远点的索引
    new_xyz = index_points(xyz, fps_idx)          # 采样点的坐标
    idx = query_ball_point(radius, nsample, xyz, new_xyz)   # 为每个采样点找到局部相邻点的索引
    grouped_xyz = index_points(xyz, idx)  # [B, npoint, nsample, C]
    grouped_xyz_norm = grouped_xyz - new_xyz.view(B, S, 1, C)   # 计算每个局部相邻点相对于采样点的坐标偏差，以便获得相对坐标

    if points is not None:
        grouped_points = index_points(points, idx)  # 基于相邻点的索引从输入点云的数据中提取相邻点的特征数据
        new_points = torch.cat([grouped_xyz_norm, grouped_points], dim=-1)  # [B, npoint, nsample, C+D] 坐标和特征
    else:
        new_points = grouped_xyz_norm   # 只有坐标
    if returnfps:   # 是否需要返回采样点的索引
        return new_xyz, new_points, grouped_xyz, fps_idx
    else:
        return new_xyz, new_points


def sample_and_group_all(xyz, points):
    """
    将输入的点云中的所有点视为一个采样点，并为每个点收集所有点的相邻点
    Input:
        xyz: input points position data, [B, N, 3]
        points: input points data, [B, N, D]
    Return:
        new_xyz: sampled points position data, [B, 1, 3]
        new_points: sampled points data, [B, 1, N, 3+D]
    """
    device = xyz.device
    B, N, C = xyz.shape
    new_xyz = torch.zeros(B, 1, C).to(device)       # 虚拟的一个采样点
    grouped_xyz = xyz.view(B, 1, N, C)              # 所有N个点都是这一个采样点的邻域内的点
    if points is not None:
        new_points = torch.cat([grouped_xyz, points.view(B, 1, N, -1)], dim=-1)
    else:
        new_points = grouped_xyz
    return new_xyz, new_points


class STNkd(nn.Module):  # Spatial Transformer Network 学习k*k的变换矩阵
    def __init__(self, k=3):
        super(STNkd, self).__init__()
        self.conv1 = torch.nn.Conv1d(k, 64, 1)
        self.conv2 = torch.nn.Conv1d(64, 128, 1)
        self.conv3 = torch.nn.Conv1d(128, 1024, 1)
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, k * k)
        self.relu = nn.ReLU()

        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)
        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(256)

        self.k = k

    def forward(self, x):
        batchsize = x.size()[0]
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = torch.max(x, 2, keepdim=True)[0]
        x = x.view(-1, 1024)

        x = F.relu(self.bn4(self.fc1(x)))
        x = F.relu(self.bn5(self.fc2(x)))
        x = self.fc3(x)

        iden = Variable(torch.from_numpy(np.eye(self.k).flatten().astype(np.float32))).view(1, self.k * self.k).repeat(
            batchsize, 1)
        if x.is_cuda:
            iden = iden.cuda()
        x = x + iden
        x = x.view(-1, self.k, self.k)
        return x


class PointNetSetAbstraction(nn.Module):
    def __init__(self, npoint, radius, nsample, in_channel, mlp, group_all):
        super(PointNetSetAbstraction, self).__init__()
        self.npoint = npoint
        self.radius = radius
        self.nsample = nsample
        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()
        last_channel = in_channel
        for out_channel in mlp:
            self.mlp_convs.append(nn.Conv2d(last_channel, out_channel, 1))
            self.mlp_bns.append(nn.BatchNorm2d(out_channel))
            last_channel = out_channel
        self.group_all = group_all

    def forward(self, xyz, points):
        """
        Input:
            xyz: input points position data, [B, C, N]
            points: input points data, [B, D, N]
        Return:
            new_xyz: sampled points position data, [B, C, S]
            new_points_concat: sample points feature data, [B, D', S]

            最后返回的new_xyz和new_points分别是npoints个采样点的位置信息（坐标）和
            npoints个局部区域中的nsample个点的点云特征
        """
        xyz = xyz.permute(0, 2, 1)  # BCN->BNC N：点的数量 C：每个点的通道数
        if points is not None:
            points = points.permute(0, 2, 1)    # BDN->BND D：每个点的特征通道数

        if self.group_all:  # 将所有点视为一个采样点
            new_xyz, new_points = sample_and_group_all(xyz, points)
        else:
            new_xyz, new_points = sample_and_group(self.npoint, self.radius, self.nsample, xyz, points)
        # new_xyz: sampled points position data, [B, npoint, C]
        # new_points: sampled points data, [B, npoint, nsample, C+D]

        # 下面的代码相当于对提取出的每个局部区域应用PointNet，但是没有用到T-Net
        new_points = new_points.permute(0, 3, 2, 1)  # [B, C+D, nsample,npoint]
        for i, conv in enumerate(self.mlp_convs):
            bn = self.mlp_bns[i]
            new_points = F.relu(bn(conv(new_points)))
            # 对特征数据new_points进行卷积操作，应用批归一化和ReLU激活函数。

        new_points = torch.max(new_points, 2)[0]
        # 对特征数据new_points进行池化操作，获取每个采样点的最大特征。
        new_xyz = new_xyz.permute(0, 2, 1)
        return new_xyz, new_points


class PointNetSetAbstractionMsg(nn.Module):
    # MSG可以理解为在同一层进行采样的时候不同区域的半径radius_list和局部区域点数nsample_list可以不一样,
    # PointNet参数mlp_list也可以不一样
    def __init__(self, npoint, radius_list, nsample_list, in_channel, mlp_list, feature_transform=False):
        super(PointNetSetAbstractionMsg, self).__init__()
        self.npoint = npoint
        self.radius_list = radius_list
        self.nsample_list = nsample_list
        self.conv_blocks = nn.ModuleList()
        self.bn_blocks = nn.ModuleList()
        self.feature_transform = feature_transform
        if self.feature_transform:
            self.fstn = STNkd(k=in_channel + 3)
        for i in range(len(mlp_list)):
            convs = nn.ModuleList()
            bns = nn.ModuleList()
            last_channel = in_channel + 3
            for out_channel in mlp_list[i]:
                convs.append(nn.Conv2d(last_channel, out_channel, 1))
                bns.append(nn.BatchNorm2d(out_channel))
                last_channel = out_channel
            self.conv_blocks.append(convs)
            self.bn_blocks.append(bns)

    def forward(self, xyz, points):
        """
        Input:
            xyz: input points position data, [B, C, N]
            points: input points data, [B, D, N]
        Return:
            new_xyz: sampled points position data, [B, C, S]
            new_points_concat: sample points feature data, [B, D', S]
        """
        torch.autograd.set_detect_anomaly(True)
        xyz = xyz.permute(0, 2, 1)
        if points is not None:
            points = points.permute(0, 2, 1)

        B, N, C = xyz.shape
        S = self.npoint
        new_xyz = index_points(xyz, farthest_point_sample(xyz, S))      # 采样点的坐标
        new_points_list = []
        for i, radius in enumerate(self.radius_list):                   # 不同的区域半径和点数
            K = self.nsample_list[i]
            group_idx = query_ball_point(radius, K, xyz, new_xyz)
            grouped_xyz = index_points(xyz, group_idx)
            grouped_xyz -= new_xyz.view(B, S, 1, C)                     # 相对采样点的坐标
            if points is not None:
                grouped_points = index_points(points, group_idx)
                grouped_points = torch.cat([grouped_points, grouped_xyz], dim=-1)
            else:
                grouped_points = grouped_xyz

            grouped_points = grouped_points.permute(0, 3, 2, 1)  # [B, D, K, S]
            # # print("origin grouped_points shape:", grouped_points.shape)
            # if self.feature_transform:
            #     B, D, K, S = grouped_points.shape  # 获取各个维度的大小
            #     # print(f"B=%d,D=%d,K=%d,S=%d" % (B, D, K, S))
            #     grouped_points_reshaped = grouped_points.reshape(B * S, D, K).contiguous()   # 重塑为 [B*S, D, K]
            #     trans_feat = self.fstn(grouped_points_reshaped)     # 调用 T-Net 学习特征变换矩阵
            #     grouped_points_reshaped = grouped_points_reshaped.permute(0, 2, 1)  # 先调换维度再做特征变换
            #     grouped_points_reshaped_transformed = torch.bmm(grouped_points_reshaped, trans_feat)    # 特征变换
            #     grouped_points_reshaped_transformed = grouped_points_reshaped_transformed.permute(0, 2, 1)
            #     grouped_points = grouped_points_reshaped_transformed.transpose(2, 1).reshape(B, D, K, S)    # 维度还原
            #     # print("transformed grouped_points shape:", grouped_points.shape)

            for j in range(len(self.conv_blocks[i])):
                conv = self.conv_blocks[i][j]
                bn = self.bn_blocks[i][j]
                grouped_points = F.relu(bn(conv(grouped_points)))
            new_points = torch.max(grouped_points, 2)[0]  # [B, D', S]
            new_points_list.append(new_points)

        new_xyz = new_xyz.permute(0, 2, 1)
        new_points_concat = torch.cat(new_points_list, dim=1)
        return new_xyz, new_points_concat


class PointNetFeaturePropagation(nn.Module):
    def __init__(self, in_channel, mlp):
        super(PointNetFeaturePropagation, self).__init__()
        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()
        last_channel = in_channel
        for out_channel in mlp:
            self.mlp_convs.append(nn.Conv1d(last_channel, out_channel, 1))
            self.mlp_bns.append(nn.BatchNorm1d(out_channel))
            last_channel = out_channel

    def forward(self, xyz1, xyz2, points1, points2):
        """
        Input:
            xyz1: input points position data, [B, C, N]           采样前点云点的位置信息
            xyz2: sampled input points position data, [B, C, S]   采样后采样点的位置信息
            points1: input points data, [B, D, N]                 采样前点云点的特征
            points2: input points data, [B, D, S]                 采样后采样点局部区域的特征
        Return:
            new_points: upsampled points data, [B, D', N]          上采样后的点的特征
        """
        xyz1 = xyz1.permute(0, 2, 1)
        xyz2 = xyz2.permute(0, 2, 1)

        points2 = points2.permute(0, 2, 1)
        B, N, C = xyz1.shape
        _, S, _ = xyz2.shape

        if S == 1:
            interpolated_points = points2.repeat(1, N, 1)  # 将 points2 重复 N 次，以匹配输入点points1的数量
        else:
            # 插值
            dists = square_distance(xyz1, xyz2)
            dists, idx = dists.sort(dim=-1)
            dists, idx = dists[:, :, :3], idx[:, :, :3]  # [B, N, 3]

            dist_recip = 1.0 / (dists + 1e-8)
            norm = torch.sum(dist_recip, dim=2, keepdim=True)
            weight = dist_recip / norm
            interpolated_points = torch.sum(index_points(points2, idx) * weight.view(B, N, 3, 1), dim=2)

        if points1 is not None:
            points1 = points1.permute(0, 2, 1)
            new_points = torch.cat([points1, interpolated_points], dim=-1)
        else:
            new_points = interpolated_points

        new_points = new_points.permute(0, 2, 1)
        for i, conv in enumerate(self.mlp_convs):
            bn = self.mlp_bns[i]
            new_points = F.relu(bn(conv(new_points)))
        return new_points
