import torch.nn as nn
import torch
from torch.nn.functional import normalize


"""

[AAAI 2021] Contrastive Clustering
Based on https://github.com/Yunfan-Li/Contrastive-Clustering

"""


class Network(nn.Module):
    def __init__(self, resnet, feature_dim, cluster_num):
        super(Network, self).__init__()
        self.resnet = resnet
        self.feature_dim = feature_dim
        self.cluster_num = cluster_num

        self.instance_projector = nn.Sequential(
            nn.Linear(self.resnet.rep_dim, self.resnet.rep_dim),
            nn.ReLU(),
            nn.Linear(self.resnet.rep_dim, self.feature_dim),
        )
    
        self.cluster_projector = nn.Sequential(
            nn.Linear(self.resnet.rep_dim, self.resnet.rep_dim),
            nn.ReLU(),
            nn.Linear(self.resnet.rep_dim, self.cluster_num),
            nn.Softmax(dim=1)
        )

    def forward(self, x):
        h = self.resnet(x)

        z = normalize(self.instance_projector(h), dim=1) 
        c = self.cluster_projector(h)

        return z, c

    def forward_cluster(self, x):
        h = self.resnet(x)
        c = self.cluster_projector(h)
        c = torch.argmax(c, dim=1) 
        return c
    
    def forward_instance(self, x):
        h = self.resnet(x)
        z = normalize(self.instance_projector(h), dim=1)
        return z

    def forward_cluster_softlabel(self, x):
        h = self.resnet(x)
        c = self.cluster_projector(h)
        return c