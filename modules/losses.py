import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed.nn


class spatial_instance_loss(nn.Module):
    """
    Based on https://arxiv.org/pdf/2306.00984.pdf
    
    """

    def __init__(self, temperature=0.5, positive_num=1, device=None):
        super(spatial_instance_loss, self).__init__()
        self.temperature = temperature
        self.positive_num = positive_num

        self.device = device

    def compute_cross_entropy(self, p, q):
       
        q = F.log_softmax(q, dim=-1) 

        loss = torch.sum(p * q, dim=-1) 

        return -loss.mean() 

    def stablize_logits(self, logits):

        logits_max, _ = torch.max(logits, dim=-1, keepdim=True)
        logits = logits - logits_max.detach()

        return logits
    

    def forward(self, anchors_z, neighbors_z):

        i_z_tokens = torch.cat((anchors_z[:, 0, :].unsqueeze(1), neighbors_z[:, 0, :].unsqueeze(1)), dim=1)  # (B, 2, D)
        j_z_tokens = torch.cat((anchors_z[:, 1, :].unsqueeze(1), neighbors_z[:, 1, :].unsqueeze(1)), dim=1)  # (B, 2, D)

        B, N, D = i_z_tokens.shape 
   
        all_tokens = torch.cat((i_z_tokens, j_z_tokens), dim=1) 
        all_tokens = all_tokens.view(-1, D)  

        mask = torch.zeros((B * 2 * N, B * 2 * N), device=self.device)

        for b in range(B):
            start_i = b * 2 * N
            start_j = start_i + N
            pos_indices_i = list(range(start_i, start_i + self.positive_num + 1))
            pos_indices_j = list(range(start_j, start_j + self.positive_num + 1))
            neg_indices_i = list(range(start_i + self.positive_num + 1, start_i + N))
            neg_indices_j = [i + N for i in neg_indices_i]
            
            for i in pos_indices_i:
                mask[i, pos_indices_i] = 1
                mask[i, pos_indices_j] = 1 
            for j in pos_indices_j:
                mask[j, pos_indices_i] = 1
                mask[j, pos_indices_j] = 1 
                
            for i in neg_indices_i:
                mask[i, i] = 1  
                mask[i, i + N] = 1 
            for j in neg_indices_j:
                mask[j, j] = 1  
                mask[j, j - N] = 1 

        mask = mask - torch.eye(B * 2 * N, device=self.device) 
        logits_mask = torch.ones_like(mask) - torch.eye(B * 2 * N).to(self.device) 

        logits = torch.matmul(all_tokens, all_tokens.T) / self.temperature  
       
        logits = logits - (1 - logits_mask) * 1e9 

        logits = self.stablize_logits(logits) 

        p = mask / mask.sum(1, keepdim=True).clamp(min=1.0) 
        
        loss = self.compute_cross_entropy(p, logits) 

        return loss
    

class spatial_cluster_loss(nn.Module):
    def __init__(self, class_num, temperature, device):
        super(spatial_cluster_loss, self).__init__()
        self.class_num = class_num
        self.temperature = temperature
        self.device = device

        self.mask = self.mask_correlated_clusters(class_num)
        self.criterion = nn.CrossEntropyLoss(reduction="sum")
        self.similarity_f = nn.CosineSimilarity(dim=2)

    def mask_correlated_clusters(self, class_num):
        N = 2 * class_num
        mask = torch.ones((N, N))
        mask = mask.fill_diagonal_(0)
        for i in range(class_num):
            mask[i, class_num + i] = 0
            mask[class_num + i, i] = 0
        mask = mask.bool()
        return mask

    def forward(self, c_i, c_j):

        p_i = c_i.sum(0).view(-1) 
        p_i /= p_i.sum()
        ne_i = math.log(p_i.size(0)) + (p_i * torch.log(p_i)).sum()
        p_j = c_j.sum(0).view(-1)
        p_j /= p_j.sum()
        ne_j = math.log(p_j.size(0)) + (p_j * torch.log(p_j)).sum()
        ne_loss = ne_i + ne_j

        c_i = c_i.t()
        c_j = c_j.t()
        N = 2 * self.class_num
        c = torch.cat((c_i, c_j), dim=0)

        sim = self.similarity_f(c.unsqueeze(1), c.unsqueeze(0)) / self.temperature
        sim_i_j = torch.diag(sim, self.class_num)
        sim_j_i = torch.diag(sim, -self.class_num)

        positive_clusters = torch.cat((sim_i_j, sim_j_i), dim=0).reshape(N, 1)
        negative_clusters = sim[self.mask].reshape(N, -1)

        labels = torch.zeros(N).to(positive_clusters.device).long()
        logits = torch.cat((positive_clusters, negative_clusters), dim=1)
        loss = self.criterion(logits, labels)
        loss /= N

        return loss, ne_loss

        
