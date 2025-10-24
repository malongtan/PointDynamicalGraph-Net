import torch
import torch.nn as nn
import torch.nn.functional as F
from net.PointDGNet.dgcnn_utils import knn, get_graph_features
from net.PointDGNet.pointnet2_utils import PointNetSetAbstraction, PointNetSetAbstractionMsg, PointNetFeaturePropagation
from net.PointDGNet.paconv_utils import feat_trans_dgcnn, ScoreNet, get_scorenet_input
from net.PointDGNet.cuda_lib.functional import assign_score_withk as assemble_dgcnn


class DGCNNLayer(nn.Module):
    def __init__(self, in_channels, out_channels, k):
        super(DGCNNLayer, self).__init__()
        self.k = k
        self.conv2d = nn.Conv2d(in_channels * 2, out_channels, kernel_size=1)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        idx = knn(x, k=self.k)
        x = get_graph_features(x, self.k, idx)
        x = x.permute(0, 3, 1, 2)
        # x = torch.randn((1,  192, 1, 1))
        x = F.relu(self.bn(self.conv2d(x)))
        x = x.max(dim=-1, keepdim=False)[0]
        return x


class DGCnnPAConvLayer(nn.Module):
    def __init__(self, in_channels, out_channels, k):
        super(DGCnnPAConvLayer, self).__init__()
        self.k = k
        # edge conv
        self.conv2d = nn.Conv2d(in_channels * 2, out_channels, kernel_size=1)
        self.bn = nn.BatchNorm2d(out_channels)

        # paconv
        self.scorenet2 = ScoreNet(in_channels * 2, 8, hidden_unit=[16])
        tensor2 = nn.init.kaiming_normal_(torch.empty(8, out_channels * 2, out_channels), nonlinearity='relu') \
            .permute(1, 0, 2).contiguous().view(out_channels * 2, 8 * out_channels)
        self.matrice2 = nn.Parameter(tensor2, requires_grad=True)
        self.bn2 = nn.BatchNorm1d(out_channels, momentum=0.1)

    def forward(self, x):
        idx = knn(x, k=self.k)
        xyz = get_scorenet_input(x, k=self.k, idx=idx)
        x = get_graph_features(x, self.k, idx)
        x = x.permute(0, 3, 1, 2)
        x = F.relu(self.bn(self.conv2d(x)))
        x = x.max(dim=-1, keepdim=False)[0]

        x2, center2 = feat_trans_dgcnn(point_input=x, kernel=self.matrice2, m=8)
        score2 = self.scorenet2(xyz, calc_scores='softmax', bias=0)
        x = assemble_dgcnn(score=score2, point_input=x2, center_input=center2, knn_idx=idx, aggregate='sum')
        x = F.relu(self.bn2(x))

        return x


class PointDynamicalGraphNet(nn.Module):
    def __init__(self, input_channels, num_classes):
        super(PointDynamicalGraphNet, self).__init__()
        self.input_channels = input_channels
        self.num_classes = num_classes

        # 下采样层 128 64 32 16
        self.sa1 = PointNetSetAbstractionMsg(128, [5, 10], [16, 32], 3, [[16, 16, 32], [32, 32, 64]], True)
        self.sa2 = PointNetSetAbstractionMsg(64, [10, 20], [16, 32], 32 + 64, [[64, 64, 128], [64, 96, 128]], True)
        self.sa3 = PointNetSetAbstractionMsg(32, [20, 40], [16, 32], 128 + 128, [[128, 196, 256], [128, 196, 256]],
                                             True)
        self.sa4 = PointNetSetAbstractionMsg(16, [40, 80], [16, 32], 256 + 256, [[256, 256, 512], [256, 384, 512]],
                                             True)
        # 上采样层
        self.fp4 = PointNetFeaturePropagation(512 + 512 + 256 + 256, [256, 256])
        self.fp3 = PointNetFeaturePropagation(128 + 128 + 256, [256, 256])
        self.fp2 = PointNetFeaturePropagation(32 + 64 + 256, [256, 128])
        self.fp1 = PointNetFeaturePropagation(128, [128, 128, 128])

        # dgcnn层
        self.dgcnn1 = DGCNNLayer(32 + 64, 32+64, 20)
        self.dgcnn2 = DGCNNLayer(256, 256, 20)
        self.dgcnn3 = DGCNNLayer(512, 512, 20)
        self.dgcnn4 = DGCNNLayer(1024, 1024, 10)

        # dgcnn paconv
        self.dgcnn_paconv1 = DGCnnPAConvLayer(32 + 64, 32 + 64, 20)
        self.dgcnn_paconv2 = DGCnnPAConvLayer(256, 256, 20)
        self.dgcnn_paconv3 = DGCnnPAConvLayer(512, 512, 20)
        self.dgcnn_paconv4 = DGCnnPAConvLayer(1024, 1024, 10)

        # 定义输出层
        self.output_layer = nn.Conv1d(128, self.num_classes, kernel_size=1)

    def forward(self, x):
        B, C, N = x.size()

        l0_points = x
        l0_xyz = x[:, :3, :]

        l1_xyz, l1_points = self.sa1(l0_xyz, l0_points)  # set abstraction
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)
        l4_xyz, l4_points = self.sa4(l3_xyz, l3_points)

        # l1_points = self.dgcnn_paconv1(l1_points)
        # l2_points = self.dgcnn_paconv2(l2_points)
        # l3_points = self.dgcnn_paconv3(l3_points)
        # l4_points = self.dgcnn_paconv4(l4_points)

        l1_points = self.dgcnn1(l1_points)
        l2_points = self.dgcnn1(l2_points)
        l3_points = self.dgcnn1(l3_points)
        l4_points = self.dgcnn1(l4_points)

        l3_points = self.fp4(l3_xyz, l4_xyz, l3_points, l4_points)  # feature propagation
        l2_points = self.fp3(l2_xyz, l3_xyz, l2_points, l3_points)
        l1_points = self.fp2(l1_xyz, l2_xyz, l1_points, l2_points)
        l0_points = self.fp1(l0_xyz, l1_xyz, None, l1_points)

        # 应用输出层
        x = self.output_layer(l0_points)

        return x.permute(0, 2, 1)

