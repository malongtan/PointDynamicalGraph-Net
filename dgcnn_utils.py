import torch

"""
def knn(x, k):
    inner = -2 * torch.matmul(x.transpose(2, 1), x)  # b,n,c b,c,n
    # print("inner size:", inner.size())  # b,n,n
    xx = torch.sum(x ** 2, dim=1, keepdim=True)
    # print("xx size:", xx.size())        # b,1,n
    pairwise_distance = -xx - inner - xx.transpose(2, 1)
    # print("pairwise_distance size:", pairwise_distance.size())  # b,n,n

    idx = pairwise_distance.topk(k=k, dim=-1)[1].to(x.device)  # (batch_size, num_points, k)
    return idx
"""

def knn(x, k):
    # x: (B, C, P) → 转换为(B, P, C)计算距离
    x = x.permute(0, 2, 1)
    pairwise_distance = torch.cdist(x, x)  # 计算点间距离：(B, P, P)
    idx = pairwise_distance.topk(k=k, dim=-1, largest=False)[1]  # 取距离最小的k个邻居（需加largest=False！）
    return idx

def get_graph_features(x, k, idx):
    batch_size = x.size(0)
    num_points = x.size(2)
    x = x.view(batch_size, -1, num_points)
    idx_base = torch.arange(0, batch_size, device=x.device).view(-1, 1, 1) * num_points
    idx = idx + idx_base
    idx = idx.view(-1)
    _, num_dims, _ = x.size()
    x = x.transpose(2, 1).contiguous()
    neighbor = x.view(batch_size * num_points, -1)[idx, :]
    neighbor = neighbor.view(batch_size, num_points, k, num_dims)
    x = x.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)
    feature = torch.cat((neighbor - x, neighbor), dim=3)  # (xj-xi, xj): b,n,k,2c
    # print("graph feature shape:", feature.size())   # (bs, n, k, 6)
    return feature


def farthest_point_sampling(point_cloud, num_samples):
    """
    :param point_cloud: 输入点云
    :param num_samples: 需要采样的点的数量
    :return: 采样点的索引
    """
    device = point_cloud.device
    B, C, N = point_cloud.shape

    # 初始化采样点的索引和最远距离
    centroids = torch.zeros(B, num_samples, dtype=torch.long).to(device)
    distance = torch.ones(B, N).to(device) * 1e10
    farthest = torch.randint(0, N, (B,), dtype=torch.long).to(device)

    batch_indices = torch.arange(B, dtype=torch.long).to(device)

    for i in range(num_samples):
        centroids[:, i] = farthest
        centroid = point_cloud[batch_indices, :, farthest].unsqueeze(2)
        dist = torch.sum((point_cloud - centroid) ** 2, 1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.max(distance, -1)[1]

    new_point_cloud = point_cloud.gather(2, centroids.unsqueeze(1).expand(-1, C, -1))
    return new_point_cloud
