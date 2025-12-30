import sys
import os
import torch
from datasets.gen_dataset import KDD_DATA
from torch.utils.data import DataLoader
from tools.utils import load_yaml
from models.LPAD.model import LPAD
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm, trange
import torch.optim as optim
import torch.nn.functional as F
from tools.metric import pr_at_all, rank_score, pr_at_avg, pr_at_k

import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, default='LEMMA')
parser.add_argument('--system', type=str, default='Product_Review') 
parser.add_argument('--datanum', type=str, default='20210517')
parser.add_argument('--retrain', type=bool, default=False)
args = parser.parse_args()

dataset = args.dataset
system = args.system
datanum = args.datanum
retrain = args.retrain
batch_info = []
with open(f'/workspace/LPAD/datasets/KDD_data/{dataset}/{system}/{datanum}/batch_info.txt', 'r') as file:
    for line in file:
        batch_info.append(int(line.strip()))
test_bs = batch_info[0]
test_num = batch_info[1]

with open(f'/workspace/LPAD/datasets/KDD_data/{dataset}/{system}/{datanum}/column_names.txt', 'r') as file:
    columns = file.read().splitlines()
rcnums = []
with open(f'/workspace/LPAD/datasets/KDD_data/{dataset}/{system}/{datanum}/rc.txt', 'r') as f:
    for line in f:
        if line.strip():  # 忽略空行
            rcnums.append(int(line.strip()))
p2n = np.load(f'/workspace/LPAD/datasets/KDD_data/{dataset}/{system}/{datanum}/p2n.npy', allow_pickle=True).item()
p2n['kpi_latency'] = 'SLI'

def p2n_lookup(idx):
    node_name = 'unknown'
    type_name = None
    if '_pod' in columns[idx]:
        node_name = p2n[columns[idx][:columns[idx].find('_pod')]]
        type_name = 'pod'
    elif '_node' in columns[idx]:
        node_name = columns[idx][:columns[idx].find('_node')]
        type_name = 'node'
    elif columns[idx] == 'kpi_latency':
        node_name = p2n[columns[idx]]
        type_name = 'kpi'
    return node_name, type_name

# train_data = KDD_DATA(directory=os.path.join("/workspace/LPAD/datasets", "KDD_data", "LEMMA", "Product_Review", "20210517"), data_type="train")
# val_data = KDD_DATA(directory=os.path.join("/workspace/LPAD/datasets", "KDD_data", "LEMMA", "Product_Review", "20210517"), data_type="val")
test_data = KDD_DATA(directory=os.path.join("/workspace/LPAD/datasets", "KDD_data", dataset, system, datanum), data_type="test")
cfg = load_yaml(f'/workspace/LPAD/exps/exp14010531/{dataset}_{system}_{datanum}.yaml')
# num_validation_samples = 500 + 500
# train_loader = DataLoader(train_data, batch_size=64, shuffle=False, pin_memory=False)
val_loader = DataLoader(test_data, batch_size=test_bs, shuffle=False, pin_memory=False)
model = LPAD.load_from_checkpoint(checkpoint_path=f"/workspace/LPAD/exps/exp14010531/logs_{dataset}_{system}_{datanum}/normal_model.ckpt",
                                            input_dim=cfg['VAE']['INPUT_DIM'],
                                            length=cfg['VAE']['LENGTH'],
                                            z_dim=cfg['VAE']['LATENT_DIM'], 
                                            lag=cfg['VAE']['LAG'],
                                            hidden_dim=cfg['VAE']['ENC']['HIDDEN_DIM'],
                                            bound=cfg['SPLINE']['BOUND'],
                                            count_bins=cfg['SPLINE']['BINS'],
                                            order=cfg['SPLINE']['ORDER'],
                                            beta=cfg['VAE']['BETA'],
                                            gamma=cfg['VAE']['GAMMA'],
                                            sigma=cfg['VAE']['SIGMA'],
                                            lr=cfg['VAE']['LR'],
                                            bias=cfg['VAE']['BIAS'],
                                            use_warm_start=cfg['SPLINE']['USE_WARM_START'],
                                            spline_pth=cfg['SPLINE']['PATH'],
                                            decoder_dist=cfg['VAE']['DEC']['DIST'],
                                            correlation=cfg['MCC']['CORR'],
                                            ground_truth=False,
                                            val_bs=test_bs)
for param in model.parameters():
    param.requires_grad = False
model.init_intv_mat()
device = torch.device("cuda:4")
model.eval().to(device);
batch = None
for i, tmp in enumerate(val_loader):
    batch = tmp
    if i == test_num:
        break
batch = {k: v.to(device) for k, v in batch.items()}

batch_size, length, ts_dim = batch['s1'].shape
latent_dim = model.z_dim
zs, mu, logvar = model.forward(batch['s1'], random_sampling=False)
zs_flat = zs.contiguous().view(-1, latent_dim)
x_recon_tensor = model.dec(zs_flat).view(batch_size, length, ts_dim)
ori_mses = torch.mean((batch['s1'] - x_recon_tensor) ** 2, dim=(0, 1)).detach()

_SLI = -1
lag = model.lag
length = model.length + model.lag
eps = 1e-8
num_epochs = 3000
tau = 10

def recon_loss(x_recon, x):
    batch_size = x.size(0)
    return F.mse_loss(x_recon, x, size_average=False).div(batch_size)

# Define the loss function
def compute_loss(x_recon, x_ori, model, cur_tau, alpha=1, beta=1, gamma=1, eta=1, theta=1, zeta=1, rho=1):
    mse_loss1 = torch.nn.functional.mse_loss(x_recon[:, :, _SLI], x_ori[:, :, _SLI])
    mse_loss2 = torch.nn.functional.mse_loss(x_recon, x_ori)
    mse_per_var = torch.mean((x_recon - x_ori) ** 2, dim=(0, 1))
    smooth_good_vars = torch.sigmoid(0.1 * (ori_mses - mse_per_var))
    count_good_variables = torch.sum(smooth_good_vars)
    softmax_mat = torch.softmax(model.batch_intv_mat, dim=0)  # 按列进行 softmax
    entropy = -torch.sum(softmax_mat * torch.log(softmax_mat + eps), dim=0)  # 每列的熵值
    sparsity_penalty = torch.mean(entropy)  # 稀疏性目标是降低熵值
    y_soft = F.gumbel_softmax(model.lat_logits, tau=cur_tau, hard=False)
    y_hard = F.gumbel_softmax(model.lat_logits, tau=cur_tau, hard=True)
    lat_choice = (y_hard - y_soft).detach() + y_soft
    lat_mask = lat_choice.unsqueeze(1).repeat(1, model.batch_intv_mat.shape[1])
    softmax_mat = model.batch_intv_mat * lat_mask
    continuity_penalty = torch.mean(torch.abs(softmax_mat[:, 2:] - 2 * softmax_mat[:, 1:-1] + softmax_mat[:, :-2]))
    # prop_spar = torch.sum(torch.abs(model.intv_prop_mat))
    prop_diag = torch.sum(torch.diag(model.intv_prop_mat) ** 2)
    kpi_penalty = torch.sum(model.batch_intv_mat[21, :] ** 2)
    loss = alpha * mse_loss1 + beta * mse_loss2 + gamma * sparsity_penalty + eta * continuity_penalty - theta * count_good_variables + zeta * prop_diag + rho * kpi_penalty
    return loss, mse_loss1, mse_loss2, sparsity_penalty, continuity_penalty, count_good_variables, prop_diag, kpi_penalty

tmp = batch['s1'][:, :, :]
tmp_batch = tmp
batch_size, length, ts_dim = tmp.shape
latent_dim = model.z_dim

for param in model.parameters():
    param.requires_grad = False
model.init_intv_mat()

if os.path.exists(f"saved_pth/{dataset}_{system}_{datanum}/batch_intv_mat.pth") and not retrain:
    model.batch_intv_mat = torch.load(f"saved_pth/{dataset}_{system}_{datanum}/batch_intv_mat.pth", map_location=device)
    model.mat_val = torch.load(f"saved_pth/{dataset}_{system}_{datanum}/mat_val.pth", map_location=device)
    model.lat_logits = torch.load(f"saved_pth/{dataset}_{system}_{datanum}/lat_logits.pth", map_location=device)
else:
# Set up the optimizer
    optimizer = optim.Adam([model.batch_intv_mat], lr=0.001)
    # optimizer1 = optim.Adam([model.intv_prop_mat], lr=0.00001)
    optimizer2 = optim.Adam([model.mat_val], lr=1)
    optimizer3 = optim.Adam([model.lat_logits], lr=0.1)
    # scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=1000, gamma=0.1)

    # Training loop

    alpha = 0.0
    beta = 1
    gamma = 0.0
    eta = 0.0
    theta = 0
    zeta = 0
    rho = 0
    # gamma = 0
    # eta = 0
    early_stop_epoch = num_epochs
    recent_losses = []
    mse_loss1s = []

    for epoch in trange(num_epochs):
        optimizer.zero_grad()
        # optimizer1.zero_grad()
        optimizer2.zero_grad()
        optimizer3.zero_grad()
        # cur_tau = tau - (tau - 1) * epoch / num_epochs
        cur_tau = 0.1
        zs, mu, logvar = model.forward_with_intv(tmp_batch, batch_intv=True, prop=False, cur_tau=cur_tau)
        zs_flat = zs.contiguous().view(-1, latent_dim)
        x_recon_tensor = model.dec(zs_flat).view(batch_size, length, ts_dim)
        loss, mse_loss1, mse_loss2, sparsity_penalty, continuity_penalty, count_good_variables, prop_diag, kpi_penalty = compute_loss(x_recon_tensor, tmp, model, cur_tau, alpha, beta, gamma, eta, theta, zeta, rho)
        loss.backward()
        # torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        # optimizer1.step()
        optimizer2.step()
        optimizer3.step()
        
        # Record the loss
        recent_losses.append((mse_loss1 + mse_loss2).item())
        mse_loss1s.append(mse_loss1.item())
        if len(recent_losses) > early_stop_epoch:
            recent_losses.pop(0)
            mse_loss1s.pop(0)
        
        # Check for early stopping
        # if len(recent_losses) == early_stop_epoch and (recent_losses[-1] > recent_losses[0] or mse_loss1s[-1] > mse_loss1s[0]):
        #     print(f"Early stopping at epoch {epoch+1}")
        #     break
        
        if len(recent_losses) == early_stop_epoch and (recent_losses[-1] > recent_losses[0]):
            print(f"Early stopping at epoch {epoch+1}")
            break

        # Print the losses
        # print(f"Epoch {epoch+1:4d}/{num_epochs}, LOSS: {loss.item():.4f} SLI MSE: {alpha * mse_loss1.item():.4f}, MSE: {beta * mse_loss2.item():.4f}, Sparsity: {gamma * sparsity_penalty.item():.4f}, Continuity: {eta * continuity_penalty.item():.4f}, GVar: {count_good_variables.item():.4f}, Prop: {zeta * prop_diag.item():.4f}, KPI: {rho * kpi_penalty.item():.4f}")

    # save model parameter
    if not os.path.exists(f"saved_pth/{dataset}_{system}_{datanum}"):
        os.makedirs(f"saved_pth/{dataset}_{system}_{datanum}")
    torch.save(model.batch_intv_mat, f"saved_pth/{dataset}_{system}_{datanum}/batch_intv_mat.pth")
    torch.save(model.mat_val, f"saved_pth/{dataset}_{system}_{datanum}/mat_val.pth")
    torch.save(model.lat_logits, f"saved_pth/{dataset}_{system}_{datanum}/lat_logits.pth")

_alpha = 0.01
_beta = 1.0
# 搜索包含catalogue和cpu_usage的指标编号
# rcnums = []
# for idx, col in enumerate(columns):
#     if 'catalogue' in col and 'cpu_usage' in col:
#         rcnums.append(idx)
# print(rcnums)

# rcnums = [73]
correct_symbol = '✔️'
wrong_symbol = '❌'

tmp_batch = batch['s1'].clone()
batch_size, length, ts_dim = tmp_batch.shape
# intv_map = model.forward_with_only_prop_intv()
intv_map = model.forward_with_only_intv()
intv_score = torch.abs(torch.cat((intv_map[0, :-1, :], intv_map[:, -1, :]), dim=0)).mean(0).detach().cpu().numpy()
recon_mses = []
for sel in range(model.z_dim):
    zs, mu, logvar = model.forward_with_intv(tmp_batch, batch_intv=True, prop=False, cur_tau=-2, sel=sel)
    zs_flat = zs.contiguous().view(-1, latent_dim)
    recon_intv = model.dec(zs_flat).view(batch_size, length, ts_dim)
    recon_mses.append(ori_mses.mean().item() - F.mse_loss(recon_intv[:, :, :], batch["s1"][:, :, :]).item())
recon_mses = np.array(recon_mses)
intv_oidx = np.argmax(recon_mses)
print(f"intv_oidx: {intv_oidx}")
zs, mu, logvar = model.forward_with_intv(tmp_batch, batch_intv=True, prop=False, cur_tau=-2, sel=intv_oidx)
zs_flat = zs.contiguous().view(-1, latent_dim)
recon_intv = model.dec(zs_flat).view(batch_size, length, ts_dim)
zs, mu, logvar = model.forward(batch['s1'], random_sampling=False)
zs_flat = zs.contiguous().view(-1, latent_dim)
recon = model.dec(zs_flat).view(batch_size, length, ts_dim)
recon_score = []
for oidx in range(model.input_dim):
    recon_score.append(F.mse_loss(recon[:, :, oidx], batch["s1"][:, :, oidx]).item() - F.mse_loss(recon_intv[:, :, oidx], batch["s1"][:, :, oidx]).item())
recon_score = np.array(recon_score)
sorted_indices = list(range(model.input_dim))
sorted_indices.sort(key=lambda x: _alpha * intv_score[x] + _beta * recon_score[x], reverse=True)

for i, idx in enumerate(sorted_indices):
    # symbol = correct_symbol if idx in rcnums else wrong_symbol
    if i >= 10:
        break
    _node, _type = p2n_lookup(idx)
    mcolor = 92 if idx in rcnums else 90 if idx == 1290 else 91
    print(f"\033[{mcolor}m{i + 1:4d}\033[0m. {idx:4d}({_type:>4s}|{_node:21s}){columns[idx]:84s}, I: {intv_score[idx]:8.3f} R: {recon_score[idx]:13.3f} T: {_alpha * intv_score[idx] + _beta * recon_score[idx]:13.3f}")

gen_rcnums = sorted_indices
scores = [(gen_rcnums[i], _alpha * intv_score[i] + _beta * recon_score[i]) for i in range(len(gen_rcnums))]
# res = pr_at_all(scores, rcnums, k=10)
res = []
res.append(pr_at_k(scores, k=5, rightOne=rcnums))
res.append(pr_at_k(scores, k=10, rightOne=rcnums))
res.append(pr_at_avg(scores, rightOne=rcnums, k=model.input_dim))
res.append(rank_score(scores, rcnums))
print(res)