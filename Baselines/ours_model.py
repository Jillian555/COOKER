import torch
import dgl
import copy
import numpy as np
from Backbones.gnns import *
import torch.nn.functional as F
from torch.distributions.multivariate_normal import MultivariateNormal


def drop_feature(x, drop_prob):
    drop_mask = torch.empty((x.size(1),), dtype=torch.float32, device=x.device).uniform_(0, 1) < drop_prob
    x = x.clone()
    x[:, drop_mask] = 0
    return x


def mask_edge(graph, drop_prob):
    graph = copy.deepcopy(graph)
    num_edges = graph.number_of_edges()
    edge_delete = np.random.choice(num_edges, int(drop_prob * num_edges), replace=False)
    src, dst = graph.edges()
    not_equal = src[edge_delete].cpu() != dst[edge_delete].cpu()
    edge_delete = edge_delete[not_equal]
    graph.remove_edges(edge_delete)
    return graph


def addedges(subgraph):
    subgraph = copy.deepcopy(subgraph)
    nodedegree = subgraph.in_degrees().cpu()
    isolated_nodes = torch.where(nodedegree == 1)[0]
    connected_nodes = torch.where(nodedegree != 1)[0]
    isolated_nodes = isolated_nodes.numpy()
    connected_nodes = connected_nodes.numpy()
    randomnode = np.random.choice(connected_nodes, isolated_nodes.shape[0])
    srcs = np.concatenate([isolated_nodes, randomnode])
    dsts = np.concatenate([randomnode, isolated_nodes])
    subgraph.add_edges(srcs, dsts)
    return subgraph


def torch_cov(tensor):
    tensor = tensor - tensor.mean(dim=0)
    cov = (tensor.T @ tensor) / (tensor.shape[0] - 1)
    return cov


class NET(torch.nn.Module):
    """
    Bare model baseline for NCGL tasks

    :param model: The backbone GNNs, e.g. GCN, GAT, GIN, etc.
    :param task_manager: Mainly serves to store the indices of the output dimensions corresponding to each task
    :param args: The arguments containing the configurations of the experiments including the training parameters like the learning rate, the setting confugurations like class-IL and task-IL, etc. These arguments are initialized in the train.py file and can be specified by the users upon running the code.

    """

    def __init__(self,
                 model,
                 task_manager,
                 args):
        """
        The initialization of the baseline

        :param model: The backbone GNNs, e.g. GCN, GAT, GIN, etc.
        :param task_manager: Mainly serves to store the indices of the output dimensions corresponding to each task
        :param args: The arguments containing the configurations of the experiments including the training parameters like the learning rate, the setting confugurations like class-IL and task-IL, etc. These arguments are initialized in the train.py file and can be specified by the users upon running the code.
        """
        super(NET, self).__init__()
        args.ours_args['latdim'] = int(args.ours_args['latdim'])
        args.ours_args['rank'] = int(args.ours_args['rank'])

        self.args = args
        self.task_manager = task_manager

        self.GNN_pretrain = model
        self.current_expert = None
        self.Experts = []
        self.opt = None
        self.expert_prototype = []
        self.centers_as = []

        self.GNN_proj = GCN_proj(args).cuda(args.gpu)
        for param in self.GNN_proj.parameters():
            param.requires_grad = False

        self.mse = torch.nn.MSELoss()
        self.mean_as = []
        self.cov_as = []
        self.lab_as = []
        self.old1, self.old2 = 0, 0

    def sample_negative_edges(self, g, num_samples):
        all_edges = set(g.edges())
        neg_edges = []
        while len(neg_edges) < num_samples:
            u = np.random.choice(g.nodes().cpu().numpy())
            v = np.random.choice(g.nodes().cpu().numpy())
            if (u, v) not in all_edges and (v, u) not in all_edges and u != v:
                neg_edges.append((u, v))
        return torch.tensor(neg_edges).T

    def base_training(self, args, g, features):
        opt = torch.optim.Adam(self.GNN_pretrain.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        self.GNN_pretrain.train()

        for epoch in range(2):
            opt.zero_grad()
            h = self.GNN_pretrain(g, features)
            pos_edges = g.edges()
            neg_edges = self.sample_negative_edges(g, len(pos_edges))
            pos_scores = h[pos_edges[0]] * h[pos_edges[1]]
            neg_scores = h[neg_edges[0]] * h[neg_edges[1]]
            labels = torch.cat([torch.ones(pos_scores.size()), torch.zeros(neg_scores.size())])
            scores = torch.cat([pos_scores, neg_scores])
            loss = torch.nn.functional.binary_cross_entropy_with_logits(scores.cpu(), labels.cpu())
            loss.backward()
            opt.step()

    @torch.no_grad()
    def forward(self, args, g, features, labels, test_ids, task_max):
        g_ = addedges(g)
        testprototypes = torch.mean(self.GNN_proj(g_, features)[test_ids], dim=0)
        distances = []
        for expert_prototypes_tensor in self.expert_prototype[0:task_max]:
            dist = torch.norm(expert_prototypes_tensor - testprototypes)
            distances.append(dist)
        distances = torch.tensor(distances)
        prob = torch.exp(-distances)
        _, expert_index_proto = torch.max(prob, dim=0)
        expert_index = expert_index_proto.item()
        expert = self.Experts[expert_index]
        expert.eval()
        self.args.agnostic_expert.eval()
        x_expert_index = copy.deepcopy(expert(g, features, test=True, t=expert_index).detach())
        centers_as_expert_index = self.centers_as[expert_index]
        output = F.linear(F.normalize(x_expert_index, p=2, dim=-1), F.normalize(centers_as_expert_index, p=2, dim=-1))
        torch.cuda.empty_cache()
        offset1 = 0
        for d in range(expert_index):
            offset1 += args.n_cls_ds[d]
        labels = labels - offset1
        return output, labels

    def sim(self, z1, z2):
        z1 = F.normalize(z1, p=2, dim=1)
        z2 = F.normalize(z2, p=2, dim=1)
        return torch.mm(z1, z2.t())

    def semi_loss(self, z1, z2, tau):
        f = lambda x: torch.exp(x / tau)
        refl_sim = f(self.sim(z1, z1))
        between_sim = f(self.sim(z1, z2))
        return -torch.log(between_sim.diag() / (refl_sim.sum(1) + between_sim.sum(1) - refl_sim.diag()))

    def getprototype(self, g, features, train_ids, cur_d, k=3):
        neighbor_agg = SGC_Agg(k=k)
        features = neighbor_agg(g, features)
        degs = g.in_degrees().float().clamp(min=1)
        norm = torch.pow(degs, -0.5)
        norm = norm.to(features.device).unsqueeze(1)
        features = features * norm
        if cur_d:
            prototype = features
        else:
            prototype = torch.mean(features[train_ids], dim=0)
        return prototype

    def expert_training(self, args, expert, old_agnostic_expert, centers, opt, g, features, labels, train_ids, epochs,
                        t):
        if t > 0:
            torch.manual_seed(0)
            torch.cuda.manual_seed_all(0)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

            sampled_datas = []
            sampled_gs = []
            sampled_labels = []
            for tt in range(t):
                sampled_data = []
                sampled_label = []
                num_sampled_pcls = int(args.ours_args['n'])
                for c_id in range(self.centers_as[tt].shape[0]):
                    cls_mean = self.mean_as[tt][c_id].to(args.gpu)
                    cls_cov = self.cov_as[tt][c_id].to(args.gpu)
                    m = MultivariateNormal(cls_mean.float(), cls_cov.float())
                    sampled_data_single = m.sample(sample_shape=(num_sampled_pcls,))
                    sampled_data.append(sampled_data_single)
                    sampled_label.extend([c_id] * num_sampled_pcls)
                sampled_data = torch.cat(sampled_data).to(args.gpu)
                sampled_label = torch.tensor(sampled_label).to(args.gpu)
                u_v = []
                for u, v in zip(list(range(len(sampled_data))), list(range(len(sampled_data)))):
                    u_v.append((u, v))

                sampled_g = dgl.graph(u_v).to(args.gpu)
                sampled_datas.append(sampled_data)
                sampled_gs.append(sampled_g)
                sampled_labels.append(sampled_label)

        expert.train()
        self.args.agnostic_expert.train()
        centers.requires_grad = True
        for epoch in range(epochs):
            X, h_spe1, h_agn1, h_spe2, h_agn2 = expert(g, features, 1)
            labels_matrix = labels[train_ids].unsqueeze(1) == labels[train_ids].unsqueeze(0)
            pos_mask = labels_matrix.fill_diagonal_(0)
            neg_mask = ~labels_matrix
            loss_caa = 0
            g_aug = mask_edge(g, drop_prob=0.2)
            features_aug = drop_feature(features, drop_prob=0.3)
            X_aug, h_spe1_aug, h_agn1_aug, h_spe2_aug, h_agn2_aug = expert(g_aug, features_aug, 1)

            similarity_matrix1 = self.sim(h_agn1[train_ids], h_agn1_aug[train_ids])
            pos_sim1 = similarity_matrix1 * pos_mask.float()
            neg_sim1 = similarity_matrix1 * neg_mask.float()
            pos_exp1 = torch.exp(pos_sim1).sum(dim=1)
            neg_exp1 = torch.exp(neg_sim1).sum(dim=1)
            loss_caa += -torch.log(pos_exp1 / (pos_exp1 + neg_exp1)).mean()
            similarity_matrix2 = self.sim(h_agn2[train_ids], h_agn2_aug[train_ids])
            pos_sim2 = similarity_matrix2 * pos_mask.float()
            neg_sim2 = similarity_matrix2 * neg_mask.float()
            pos_exp2 = torch.exp(pos_sim2).sum(dim=1)
            neg_exp2 = torch.exp(neg_sim2).sum(dim=1)
            loss_caa += -torch.log(pos_exp2 / (pos_exp2 + neg_exp2)).mean()
            loss_caa = loss_caa * args.ours_args['caa_coef'] * 0.5

            loss_comp = 0
            hagn1 = F.normalize(h_agn1[train_ids], p=2, dim=-1)
            hagn2 = F.normalize(h_agn2[train_ids], p=2, dim=-1)
            hspe1 = F.normalize(h_spe1[train_ids], p=2, dim=-1)
            hspe2 = F.normalize(h_spe1[train_ids], p=2, dim=-1)
            cross1 = torch.mean(torch.mm(hagn1.t(), copy.deepcopy(hspe1.detach())))
            loss_comp += torch.abs(cross1)
            cross2 = torch.mean(torch.mm(hagn2.t(), copy.deepcopy(hspe2.detach())))
            loss_comp += torch.abs(cross2)
            loss_comp = loss_comp * args.ours_args['comp_coef'] * 0.5

            offset1 = 0
            for d in range(t):
                offset1 += args.n_cls_ds[d]
            offset2 = 0
            for d in range(t + 1):
                offset2 += args.n_cls_ds[d]
            logits = F.linear(F.normalize(X, p=2, dim=-1), F.normalize(centers, p=2, dim=-1))

            label_freq_all = []
            for cluster_id in range(centers.shape[0]):
                label_freq_all.append(len(list(
                    set(((labels - offset1) == cluster_id).nonzero().view(-1).tolist()) & set(train_ids))))
            loss_w_ = [1. / max(i, 1) for i in label_freq_all]
            loss_w_ = torch.tensor(loss_w_).to(device='cuda:{}'.format(args.gpu))
            loss_ce = F.cross_entropy(logits[train_ids], labels[train_ids] - offset1, weight=loss_w_)

            loss_taa = 0
            if t > 0 and args.ours_args['taa_coef'] > 0:
                for tt in range(t):
                    output_new = self.args.agnostic_expert(sampled_gs[tt], sampled_datas[tt])
                    output_old = old_agnostic_expert(sampled_gs[tt], sampled_datas[tt])
                    N = output_old.shape[0]
                    sim_no_diag = self.sim(output_old, output_old).clone()
                    sim_no_diag.fill_diagonal_(float('-inf'))
                    num_edges = int(args.ours_args['edge_ratio'] * N * (N - 1))
                    flat_idx = torch.topk(sim_no_diag.view(-1), num_edges).indices
                    row = flat_idx // N
                    col = flat_idx % N
                    embeddings_new = torch.abs(output_new[row] - output_new[col])
                    embeddings_old = torch.abs(output_old[row] - output_old[col])
                    loss_taa_ = self.mse(F.normalize(embeddings_new, p=2, dim=-1),
                                         copy.deepcopy(F.normalize(embeddings_old, p=2, dim=-1).detach()))
                    loss_taa += loss_taa_

            loss_taa = loss_taa * args.ours_args['taa_coef']
            loss = loss_ce + loss_caa + loss_taa + loss_comp
            opt.zero_grad()
            loss.backward()
            opt.step()

            with torch.no_grad():
                ssagn1 = self.get_importance(self.args.agnostic_expert.gat_layers[0])
                ssagn2 = self.get_importance(self.args.agnostic_expert.gat_layers[1])
                ssspe1 = self.get_importance(self.current_expert.gat_layers[0])
                ssspe2 = self.get_importance(self.current_expert.gat_layers[1])
            self.args.ours_args['w_ratio1'] = (ssagn1 / (ssspe1 + ssagn1))
            self.args.ours_args['w_ratio2'] = (ssagn2 / (ssspe2 + ssagn2))

            if epoch == epochs - 1:
                cls_features = self.getprototype(g, features, train_ids, True)
                class_mean, class_cov = [], []
                for cluster_id in range(self.centers.shape[0]):
                    cluster_indices = list(
                        set(((labels - offset1) == cluster_id).nonzero().view(-1).tolist()) & set(train_ids))
                    class_mean.append(torch.mean(cls_features[cluster_indices], dim=0))
                    class_cov.append(
                        torch_cov(torch.tensor(cls_features[cluster_indices], dtype=torch.float64)) + torch.eye(
                            features.shape[1]).to(args.gpu) * 1e-3)
                class_labels = torch.tensor(list(range(len(centers))))
                self.mean_as.append(class_mean)
                self.cov_as.append(class_cov)
                self.lab_as.append(class_labels)
                self.args.w_a_store[t][0] = self.args.ours_args['w_ratio1']
                self.args.w_a_store[t][1] = self.args.ours_args['w_ratio2']

    def get_importance(self, model):
        importance_scores = []
        for param in model.parameters():
            if param.grad is not None:
                contribution = param.grad * param.data
                importance_scores.append(contribution.view(-1))
        if not importance_scores:
            return torch.tensor(0.0)
        all_contributions = torch.cat(importance_scores)
        return all_contributions.abs().sum()

    def observe(self, args, g, features, labels, t, train_ids, epochs, old_agnostic_expert):
        if t == 0:
            self.base_training(args, g, features)
            for param in self.GNN_pretrain.parameters():
                param.requires_grad = False
            self.args.agnostic_expert = Agnostic_GCN_LoRA(args, self.GNN_pretrain).to(device='cuda:{}'.format(args.gpu))
            self.old1, self.old2 = self.args.ours_args['w_ratio1'], self.args.ours_args['w_ratio2']

        self.args.ours_args['w_ratio1'], self.args.ours_args['w_ratio2'] = self.old1, self.old2
        self.current_expert = GCN_LoRA(args, self.GNN_pretrain).to(device='cuda:{}'.format(args.gpu))
        num_cls = (labels.max() - labels.min()) + 1
        args.n_cls_ds[t] = num_cls
        self.centers = torch.nn.Parameter(
            torch.randn(num_cls.item(), args.GCN_args['h_dims'][0], device='cuda:{}'.format(args.gpu)))
        self.opt = torch.optim.Adam(
            list(self.args.agnostic_expert.parameters()) + list(self.current_expert.parameters()) + [self.centers],
            lr=args.lr, weight_decay=args.weight_decay)
        self.expert_training(args, self.current_expert, old_agnostic_expert, self.centers, self.opt, g, features,
                             labels, train_ids, epochs, t)
        for param in self.current_expert.parameters():
            param.requires_grad = False
        self.current_expert.eval()
        self.args.agnostic_expert.eval()
        self.centers.requires_grad = False

        g_ = addedges(g)
        self.expert_prototype.append(torch.mean(self.GNN_proj(g_, features)[train_ids], dim=0))
        self.Experts.append(self.current_expert)
        self.centers_as.append(self.centers)
        torch.cuda.empty_cache()
