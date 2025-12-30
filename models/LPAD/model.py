import pytorch_lightning as pl
from .components.mlp import MLPEncoder, MLPDecoder, Inference
import torch.nn as nn
from .components.transition import PNLTransitionPrior as prior
import torch
from .components.transforms import ComponentWiseSpline
import torch.distributions as D
from .components.tc import Discriminator, permute_dims
from torch.nn import functional as F
from .metrics.correlation import compute_mcc
import torch
import math

class LPAD(pl.LightningModule):
    def __init__(
        self,
        input_dim,
        length,
        z_dim, 
        lag,
        hidden_dim=128,
        bound=5,
        count_bins=8,
        order='linear',
        lr=1e-4,
        beta=0.0025,
        gamma=0.0075,
        sigma=1e-6,
        bias=False,
        use_warm_start=False,
        spline_pth=None,
        decoder_dist='gaussian',
        correlation='Pearson',
        ground_truth=True,
        val_bs=128
    ):
        super().__init__()
        self.z_dim = z_dim
        self.lag = lag
        self.input_dim = input_dim
        self.lr = lr
        self.lag = lag
        self.length = length
        self.beta = beta
        self.gamma = gamma
        self.sigma = sigma
        self.correlation = correlation
        self.decoder_dist = decoder_dist
        self.hidden_dim = hidden_dim
        self.enc = MLPEncoder(latent_size=z_dim,
                              input_dim=input_dim,
                              num_layers=4, 
                              hidden_dim=hidden_dim)
        self.dec = MLPDecoder(latent_size=z_dim,
                              output_dim=input_dim,
                              num_layers=2,
                              hidden_dim=hidden_dim)
        self.rnn = nn.GRU(input_size=z_dim, 
                          hidden_size=hidden_dim, 
                          num_layers=1, 
                          batch_first=True, 
                          bidirectional=True)
        self.net = Inference(lag=lag,
                             z_dim=z_dim, 
                             hidden_dim=hidden_dim, 
                             num_layers=1)
        self.transition_prior = prior(lags=lag,
                                      latent_size=z_dim)
        self.spline = ComponentWiseSpline(input_dim=z_dim,
                                          bound=bound,
                                          count_bins=count_bins,
                                          order=order)

        if use_warm_start:
            self.spline.load_state_dict(torch.load(spline_pth, 
                                        map_location=torch.device('cpu')))
            print("Load pretrained spline flow", flush=True)
        
        self.discriminator = Discriminator(z_dim = z_dim*self.length)

        # base distribution for calculation of log prob under the model
        self.register_buffer('base_dist_mean', torch.zeros(self.z_dim))
        self.register_buffer('base_dist_var', torch.eye(self.z_dim))

        self.ground_truth = ground_truth
        self.val_bs = val_bs
        self.intv_mat = torch.zeros((z_dim, length + lag))
        self.batch_intv_mat = torch.zeros((z_dim, val_bs + length + lag - 1))
        self.prop_lag = 1
        self.intv_prop_mat = torch.zeros((self.prop_lag * z_dim, z_dim))
        self.mat_val = torch.ones((1,))
        self.lat_logits = torch.zeros((self.z_dim,))
    
    @property
    def base_dist(self):
        return D.MultivariateNormal(self.base_dist_mean, self.base_dist_var)

    def inference(self, ft, random_sampling=True, intv=False, bidx=0, tidx=0, lidx=0, noise_scale=0.1, plus=1, hard=False, hard_val=0, fix_add=False, fix_val=0, tstart=0, tend=0, stack=False, vstart=0, vend=1):
        output, h_n = self.rnn(ft)
        batch_size, length, _ = output.shape
        zs, mus, logvars = [], [], []
        for tau in range(self.lag):
            zs.append(torch.ones((batch_size, self.z_dim), device=output.device))
        add_val = torch.linspace(vstart, vend, steps=batch_size, device=output.device) if stack else None
        for t in range(length):
            mid = torch.cat(zs[-self.lag:], dim=1) # (batch, lag*z_dim)
            inputs = torch.cat([mid, output[:,t,:]], dim=1)  # (batch, lag*z_dim+2*hidden_dim)
            distributions = self.net(inputs)
            mu = distributions[:, :self.z_dim]
            logvar = distributions[:, self.z_dim:]
            zt = self.reparameterize(mu, logvar, random_sampling)
            if not stack:
                if intv and (t == tidx or (tidx == -1 and t >= tstart and t <= tend)):
                    if not hard:
                        if not fix_add:
                            zt[bidx, lidx] += plus * torch.distributions.Laplace(0, noise_scale).sample()
                        else:
                            zt[bidx, lidx] += fix_val
                    else:
                        zt[bidx, lidx] = hard_val
            elif t >= tstart and t <= tend:
                zt[:, lidx] += add_val
            zs.append(zt)
            mus.append(mu)
            logvars.append(logvar)

        zs = torch.squeeze(torch.stack(zs, dim=1))
        zs = zs[:,self.lag:]
        mus = torch.squeeze(torch.stack(mus, dim=1))
        logvars = torch.squeeze(torch.stack(logvars, dim=1))
        return zs, mus, logvars
    
    def reparameterize(self, mean, logvar, random_sampling=True):
        if random_sampling:
            eps = torch.randn_like(logvar)
            std = torch.exp(0.5*logvar)
            z = mean + eps*std
            return z
        else:
            return mean
        
    def reconstruction_loss(self, x, x_recon, distribution):
        batch_size = x.size(0)
        assert batch_size != 0

        if distribution == 'bernoulli':
            recon_loss = F.binary_cross_entropy_with_logits(
                x_recon, x, size_average=False).div(batch_size)

        elif distribution == 'gaussian':
            recon_loss = F.mse_loss(x_recon, x, size_average=False).div(batch_size)

        elif distribution == 'sigmoid_gaussian':
            x_recon = F.sigmoid(x_recon)
            recon_loss = F.mse_loss(x_recon, x, size_average=False).div(batch_size)

        return recon_loss

    def init_intv_mat(self):
        self.intv_mat = nn.Parameter(self.intv_mat)
        # nn.init.kaiming_uniform_(self.intv_mat, a=math.sqrt(5))
        nn.init.constant_(self.intv_mat, 0)
        self.batch_intv_mat = nn.Parameter(self.batch_intv_mat, requires_grad=True)
        # nn.init.kaiming_uniform_(self.batch_intv_mat, a=math.sqrt(5))
        nn.init.constant_(self.batch_intv_mat, 0)
        # self.intv_prop_mat = nn.Parameter(self.intv_prop_mat, requires_grad=True)
        # self.intv_prop_mat.data = self.net.f1.weight.data[:8, :].T.detach()
        self.intv_prop_mat = nn.Parameter(self.intv_prop_mat, requires_grad=True)
        # nn.init.kaiming_uniform_(self.intv_prop_mat, a=math.sqrt(5))
        nn.init.constant_(self.intv_prop_mat, 0)
        self.mat_val = nn.Parameter(self.mat_val, requires_grad=True)
        # self.lat_logits = nn.Parameter(self.lat_logits, requires_grad=True)
        # nn.init.constant_(self.lat_logits, 1 / self.z_dim)
        self.lat_logits = nn.Parameter((torch.cat([torch.ones((self.z_dim - 1,)), torch.tensor([1.0])]) / self.z_dim).to(self.batch_intv_mat.device), requires_grad=True)

    
    def inference_with_intv(self, ft, random_sampling=True):
        output, h_n = self.rnn(ft)
        batch_size, length, _ = output.shape
        zs, mus, logvars = [], [], []
        for tau in range(self.lag):
            zs.append(torch.ones((batch_size, self.z_dim), device=output.device))
        for t in range(length):
            mid = torch.cat(zs[-self.lag:], dim=1) # (batch, lag*z_dim)
            inputs = torch.cat([mid, output[:,t,:]], dim=1)  # (batch, lag*z_dim+2*hidden_dim)
            distributions = self.net(inputs)
            mu = distributions[:, :self.z_dim]
            logvar = distributions[:, self.z_dim:]
            zt = self.reparameterize(mu, logvar, random_sampling)
            zt += self.intv_mat[:, t].unsqueeze(0).repeat(batch_size, 1)
            zs.append(zt)
            mus.append(mu)
            logvars.append(logvar)
        zs = torch.squeeze(torch.stack(zs, dim=1))
        if zs.dim() == 2:
            zs = zs.unsqueeze(0)
        zs = zs[:,self.lag:]
        mus = torch.squeeze(torch.stack(mus, dim=1))
        logvars = torch.squeeze(torch.stack(logvars, dim=1))
        return zs, mus, logvars

    def forward_with_only_intv(self, mask=-1):
        # softmax_mat = torch.softmax(self.batch_intv_mat, dim=0) * self.mat_val
        batch_size = self.val_bs
        # cur_tau = 0.1
        # y_soft = F.gumbel_softmax(self.lat_logits, tau=cur_tau, hard=False)
        # y_hard = F.gumbel_softmax(self.lat_logits, tau=cur_tau, hard=True)
        # lat_choice = (y_hard - y_soft).detach() + y_soft
        # lat_mask = lat_choice.unsqueeze(1).repeat(1, self.batch_intv_mat.shape[1])
        # softmax_mat = self.batch_intv_mat * lat_mask * self.mat_val
        softmax_mat = self.get_softmax_mat()
        if mask >= 0:
            softmax_mat[mask, :] = 0
        zs, mus, logvars = [], [], []
        for tau in range(self.lag):
            zs.append(torch.ones((batch_size, self.z_dim), device=self.batch_intv_mat.device))
        for t in range(self.length + self.lag):
            mid = torch.cat(zs[-self.lag:], dim=1)
            # if mask >= 0:
            #     for j in range(self.lag):
            #         mid[:, self.z_dim * j + mask] = 0
            inputs = torch.cat([mid, torch.zeros((batch_size, 2 * self.hidden_dim), device=self.batch_intv_mat.device)], dim=1)
            distributions = self.net(inputs)
            mu = distributions[:, :self.z_dim]
            logvar = distributions[:, self.z_dim:]
            zt = self.reparameterize(mu, logvar, random_sampling=False)
            # zt += self.batch_intv_mat[:, t: t + batch_size].T
            # assert softmax_mat[:, t: t + batch_size].sum() < 0.01
            zt += softmax_mat[:, t: t + batch_size].T
            zs.append(zt)
            mus.append(mu)
            logvars.append(logvar)
        zs = torch.squeeze(torch.stack(zs, dim=1))
        if zs.dim() == 2:
            zs = zs.unsqueeze(0)
        zs = zs[:,self.lag:]
        mus = torch.squeeze(torch.stack(mus, dim=1))
        logvars = torch.squeeze(torch.stack(logvars, dim=1))
        zs_flat = zs.contiguous().view(-1, self.z_dim)
        x_recon_tensor = self.dec(zs_flat).view(batch_size, self.length + self.lag, self.input_dim)
        return x_recon_tensor

    def inference_with_batch_intv(self, ft, random_sampling=True, cur_tau=0, sel=0, mask=-1):
        output, h_n = self.rnn(ft)
        batch_size, length, _ = output.shape
        zs, mus, logvars = [], [], []
        zscopy = []
        # softmax_mat = torch.softmax(self.batch_intv_mat, dim=0) * self.mat_val
        if cur_tau >= 0:
            y_soft = F.gumbel_softmax(self.lat_logits, tau=cur_tau, hard=False)
            # y_hard = F.gumbel_softmax(self.lat_logits, tau=cur_tau, hard=True)
            # lat_choice = (y_hard - y_soft).detach() + y_soft
            lat_choice = y_soft
            lat_mask = lat_choice.unsqueeze(1).repeat(1, self.batch_intv_mat.shape[1])
            softmax_mat = self.batch_intv_mat * lat_mask * self.mat_val
        elif cur_tau == -1:
            softmax_mat = self.get_softmax_mat()
        else:
            lat_choice = (self.lat_logits == self.lat_logits[sel]).float()
            lat_mask = lat_choice.unsqueeze(1).repeat(1, self.batch_intv_mat.shape[1])
            softmax_mat = self.batch_intv_mat * lat_mask * self.mat_val
        if mask >= 0:
            softmax_mat[mask, :] = 0
        # import pdb; pdb.set_trace()
        for tau in range(self.lag):
            zs.append(torch.ones((batch_size, self.z_dim), device=output.device))
        for tau in range(self.lag):
            zscopy.append(torch.ones((batch_size, self.z_dim), device=output.device))
        # for tau in range(self.lag):
        #     intvs.append(torch.zeros((batch_size, self.z_dim), device=output.device))
            # zs.append(torch.zeros((batch_size, self.z_dim), device=output.device))
        for t in range(length):
            mid = torch.cat(zs[-self.lag:], dim=1) # (batch, lag*z_dim)
            # if mask >= 0:
            #     for j in range(self.lag):
            #         mid[:, self.z_dim * j + mask] = 0
            inputs = torch.cat([mid, output[:,t,:]], dim=1)  # (batch, lag*z_dim+2*hidden_dim)
            distributions = self.net(inputs)
            mu = distributions[:, :self.z_dim]
            logvar = distributions[:, self.z_dim:]
            zt = self.reparameterize(mu, logvar, random_sampling)
            midcopy = torch.cat(zscopy[-self.lag:], dim=1)
            inputscopy = torch.cat([midcopy, output[:,t,:]], dim=1)
            distributionscopy = self.net(inputscopy)
            mucopy = distributionscopy[:, :self.z_dim]
            logvarcopy = distributionscopy[:, self.z_dim:]
            ztcopy = self.reparameterize(mucopy, logvarcopy, random_sampling)
            # import pdb; pdb.set_trace()
            # zt += self.batch_intv_mat[:, t: t + batch_size].T
            zt += softmax_mat[:, t: t + batch_size].T
            if mask >= 0:
                zt[:, mask] = ztcopy[:, mask]
            # intv = torch.matmul(torch.cat(intvs[-self.lag:], dim=1), self.net.f1.weight)[:, :self.z_dim]
            # intv += softmax_mat[:, t: t + batch_size].T
            # if mask >= 0:
            #     intv[:, mask] = 0 
            # assert intv.mean() < 0.01
            zs.append(zt)
            zscopy.append(ztcopy)
            mus.append(mu)
            logvars.append(logvar)
            # intvs.append(intv)
        zs = torch.squeeze(torch.stack(zs, dim=1))
        zscopy = torch.squeeze(torch.stack(zscopy, dim=1))
        # intvs = torch.squeeze(torch.stack(intvs, dim=1))
        if zs.dim() == 2:
            zs = zs.unsqueeze(0)
        zs = zs[:,self.lag:]
        zscopy = zscopy[:,self.lag:]
        # intvs = intvs[:,self.lag:]
        # zs += intvs
        mus = torch.squeeze(torch.stack(mus, dim=1))
        # mus += intvs
        logvars = torch.squeeze(torch.stack(logvars, dim=1))
        return zs, mus, logvars


    def inference_with_prop_intv(self, ft, random_sampling=True, cur_tau=0, sel=0):
        output, h_n = self.rnn(ft)
        batch_size, length, _ = output.shape
        zs, mus, logvars, intvs = [], [], [], []
        # softmax_mat = torch.softmax(self.batch_intv_mat, dim=0) * self.mat_val
        # softmax_mat = self.batch_intv_mat * self.mat_val
        if cur_tau >= 0:
            y_soft = F.gumbel_softmax(self.lat_logits, tau=cur_tau, hard=False)
            y_hard = F.gumbel_softmax(self.lat_logits, tau=cur_tau, hard=True)
            lat_choice = (y_hard - y_soft).detach() + y_soft
            lat_mask = lat_choice.unsqueeze(1).repeat(1, self.batch_intv_mat.shape[1])
            softmax_mat = self.batch_intv_mat * lat_mask * self.mat_val
        elif cur_tau == -1:
            softmax_mat = self.get_softmax_mat()
        else:
            lat_choice = (self.lat_logits == self.lat_logits[sel]).float()
            lat_mask = lat_choice.unsqueeze(1).repeat(1, self.batch_intv_mat.shape[1])
            softmax_mat = self.batch_intv_mat * lat_mask * self.mat_val
        for tau in range(self.lag):
            zs.append(torch.ones((batch_size, self.z_dim), device=output.device))
        for tau in range(self.prop_lag):
            intvs.append(torch.ones((batch_size, self.z_dim), device=output.device))
        for t in range(length):
            mid = torch.cat(zs[-self.lag:], dim=1) # (batch, lag*z_dim)
            inputs = torch.cat([mid, output[:,t,:]], dim=1)  # (batch, lag*z_dim+2*hidden_dim)
            distributions = self.net(inputs)
            mu = distributions[:, :self.z_dim]
            logvar = distributions[:, self.z_dim:]
            zt = self.reparameterize(mu, logvar, random_sampling)
            # import pdb; pdb.set_trace()
            # zt += self.batch_intv_mat[:, t: t + batch_size].T
            intv = torch.matmul(torch.cat(intvs[-self.prop_lag:], dim=1), self.intv_prop_mat) + softmax_mat[:, t: t + batch_size].T
            zs.append(zt)
            mus.append(mu)
            logvars.append(logvar)
            intvs.append(intv)
        zs = torch.squeeze(torch.stack(zs, dim=1))
        intvs = torch.squeeze(torch.stack(intvs, dim=1))
        zs = zs[:,self.lag:]
        intvs = intvs[:,self.prop_lag:]
        zs += intvs
        mus = torch.squeeze(torch.stack(mus, dim=1))
        mus += intvs
        logvars = torch.squeeze(torch.stack(logvars, dim=1))
        return zs, mus, logvars


    def forward_with_only_prop_intv(self):
        # output, h_n = self.rnn(ft)
        # batch_size, length, _ = output.shape
        batch_size = self.val_bs
        # softmax_mat = torch.softmax(self.batch_intv_mat, dim=0) * self.mat_val
        # softmax_mat = self.batch_intv_mat * self.mat_val
        # cur_tau = 0.1
        # y_soft = F.gumbel_softmax(self.lat_logits, tau=cur_tau, hard=False)
        # y_hard = F.gumbel_softmax(self.lat_logits, tau=cur_tau, hard=True)
        # lat_choice = (y_hard - y_soft).detach() + y_soft
        # lat_mask = lat_choice.unsqueeze(1).repeat(1, self.batch_intv_mat.shape[1])
        # softmax_mat = self.batch_intv_mat * lat_mask * self.mat_val
        softmax_mat = self.get_softmax_mat()
        zs, mus, logvars, intvs = [], [], [], []
        for tau in range(self.lag):
            zs.append(torch.ones((batch_size, self.z_dim), device=self.batch_intv_mat.device))
        for tau in range(self.prop_lag):
            intvs.append(torch.ones((batch_size, self.z_dim), device=self.batch_intv_mat.device))
        for t in range(self.length + self.lag):
            mid = torch.cat(zs[-self.lag:], dim=1) # (batch, lag*z_dim)
            inputs = torch.cat([mid, torch.zeros((batch_size, 2 * self.hidden_dim), device=self.batch_intv_mat.device)], dim=1)  # (batch, lag*z_dim+2*hidden_dim)
            distributions = self.net(inputs)
            mu = distributions[:, :self.z_dim]
            logvar = distributions[:, self.z_dim:]
            zt = self.reparameterize(mu, logvar, False)
            # import pdb; pdb.set_trace()
            # zt += self.batch_intv_mat[:, t: t + batch_size].T
            intv = torch.matmul(torch.cat(intvs[-self.prop_lag:], dim=1), self.intv_prop_mat) + softmax_mat[:, t: t + batch_size].T
            zs.append(zt)
            mus.append(mu)
            logvars.append(logvar)
            intvs.append(intv)
        zs = torch.squeeze(torch.stack(zs, dim=1))
        intvs = torch.squeeze(torch.stack(intvs, dim=1))
        intvs = intvs[:,self.prop_lag:]
        zs = zs[:,self.lag:]
        zs += intvs
        mus = torch.squeeze(torch.stack(mus, dim=1))
        mus += intvs
        logvars = torch.squeeze(torch.stack(logvars, dim=1))
        zs_flat = zs.contiguous().view(-1, self.z_dim)
        x_recon_tensor = self.dec(zs_flat).view(batch_size, self.length + self.lag, self.input_dim)
        return x_recon_tensor


    def get_softmax_mat(self):
        cur_tau = 0.1
        y_soft = F.gumbel_softmax(self.lat_logits, tau=cur_tau, hard=False)
        y_hard = F.gumbel_softmax(self.lat_logits, tau=cur_tau, hard=True)
        lat_choice = (y_hard - y_soft).detach() + y_soft

        lat_choice = (self.lat_logits == torch.max(self.lat_logits)).float()
        lat_mask = lat_choice.unsqueeze(1).repeat(1, self.batch_intv_mat.shape[1])
        softmax_mat = self.batch_intv_mat * lat_mask * self.mat_val
        # softmax_mat = torch.softmax(self.batch_intv_mat, dim=0) * self.mat_val
        return softmax_mat


    def get_intv_mat_after_prop(self, prop=True):
        # softmax_mat = torch.softmax(self.batch_intv_mat, dim=0) * self.mat_val
        # softmax_mat = self.batch_intv_mat * self.mat_val
        # cur_tau = 0.1
        # y_soft = F.gumbel_softmax(self.lat_logits, tau=cur_tau, hard=False)
        # y_hard = F.gumbel_softmax(self.lat_logits, tau=cur_tau, hard=True)
        # lat_choice = (y_hard - y_soft).detach() + y_soft
        # lat_mask = lat_choice.unsqueeze(1).repeat(1, self.batch_intv_mat.shape[1])
        # softmax_mat = self.batch_intv_mat * lat_mask * self.mat_val
        softmax_mat = self.get_softmax_mat()
        intv_mat_after_prop = softmax_mat.clone()
        if prop:
            for i in range(self.prop_lag, self.batch_intv_mat.shape[1]):
                # import pdb; pdb.set_trace()
                intv_mat_after_prop[:, i] += torch.matmul(intv_mat_after_prop[:, i - self.prop_lag: i].flatten(), self.intv_prop_mat)
        else:
            for i in range(self.lag, self.batch_intv_mat.shape[1]):
                intv_mat_after_prop[:, i] += self.net.f1(intv_mat_after_prop[:, i - self.lag: i].flatten())[:self.z_dim]
        return intv_mat_after_prop



    def forward_with_intv(self, batch, batch_intv=False, prop=False, cur_tau=0, sel=0, mask=-1):
        x = batch['xt'] if self.ground_truth else batch
        batch_size, length, _ = x.shape
        x_flat = x.view(-1, self.input_dim)
        ft = self.enc(x_flat)
        ft = ft.view(batch_size, length, -1)
        zs, mus, logvars = self.inference_with_intv(ft, random_sampling=False) if not batch_intv else (self.inference_with_batch_intv(ft, random_sampling=False, cur_tau=cur_tau, sel=sel, mask=mask) if not prop else self.inference_with_prop_intv(ft, random_sampling=False, cur_tau=cur_tau))
        return zs, mus, logvars

    def forward(self, batch, intv=False, **kwargs):
        x = batch['xt'] if self.ground_truth else batch
        batch_size, length, _ = x.shape
        x_flat = x.view(-1, self.input_dim)
        ft = self.enc(x_flat)
        ft = ft.view(batch_size, length, -1)
        zs, mus, logvars = self.inference(ft, intv=intv, **kwargs)
        return zs, mus, logvars
    
    def training_step(self, batch, batch_idx, optimizer_idx, verbose=False):
        if verbose:
            print(f'batch_idx={batch_idx}')
        x = batch['s1']['xt'] if self.ground_truth else batch['s1']
        batch_size, length, _ = x.shape
        sum_log_abs_det_jacobians = 0
        x_flat = x.view(-1, self.input_dim)
        ft = self.enc(x_flat)
        ft = ft.view(batch_size, length, -1)
        zs, mus, logvars = self.inference(ft)
        zs_flat = zs.contiguous().view(-1, self.z_dim)
        x_recon = self.dec(zs_flat)

        x_recon = x_recon.view(batch_size, length, self.input_dim)
        mus = mus.reshape(batch_size, length, self.z_dim)
        logvars  = logvars.reshape(batch_size, length, self.z_dim)
        zs = zs.reshape(batch_size, length, self.z_dim)

        recon_loss = self.reconstruction_loss(x[:,:self.lag], x_recon[:,:self.lag], self.decoder_dist) + \
        (self.reconstruction_loss(x[:,self.lag:], x_recon[:,self.lag:], self.decoder_dist))/(length-self.lag)
        q_dist = D.Normal(mus, torch.exp(logvars / 2))
        log_qz = q_dist.log_prob(zs)
        # Past KLD
        p_dist = D.Normal(torch.zeros_like(mus[:,:self.lag]), torch.ones_like(logvars[:,:self.lag]))
        log_pz_normal = torch.sum(torch.sum(p_dist.log_prob(zs[:,:self.lag]),dim=-1),dim=-1)
        log_qz_normal = torch.sum(torch.sum(log_qz[:,:self.lag],dim=-1),dim=-1)
        kld_normal = log_qz_normal - log_pz_normal
        kld_normal = kld_normal.mean()
        # Future KLD
        log_qz_laplace = log_qz[:,self.lag:]
        residuals, logabsdet = self.transition_prior(zs)
        sum_log_abs_det_jacobians = sum_log_abs_det_jacobians + logabsdet
        es, logabsdet = self.spline(residuals.contiguous().view(-1, self.z_dim))
        es = es.reshape(batch_size, length-self.lag, self.z_dim)
        logabsdet = torch.sum(logabsdet.reshape(batch_size,length-self.lag), dim=1)
        sum_log_abs_det_jacobians = sum_log_abs_det_jacobians + logabsdet
        log_pz_laplace = torch.sum(self.base_dist.log_prob(es), dim=1) + sum_log_abs_det_jacobians
        kld_laplace = (torch.sum(torch.sum(log_qz_laplace,dim=-1),dim=-1) - log_pz_laplace) / (length-self.lag)
        kld_laplace = kld_laplace.mean()

        if optimizer_idx == 0:
            for p in self.discriminator.parameters():
                p.requires_grad = False
            D_z = self.discriminator(residuals.contiguous().view(batch_size, -1))
            tc_loss = (D_z[:, :1] - D_z[:, 1:]).mean()
            loss = recon_loss + self.beta * kld_normal + self.gamma * kld_laplace + self.sigma*tc_loss
            self.log("train_elbo_loss", loss)
            self.log("train_recon_loss", recon_loss)
            self.log("train_kld_normal", kld_normal)
            self.log("train_kld_laplace", kld_laplace)
            self.log("v_tc_loss", tc_loss)
            return loss
        
        # VAE training
        if optimizer_idx == 0:
            for p in self.discriminator.parameters():
                p.requires_grad = False
            D_z = self.discriminator(residuals.contiguous().view(batch_size, -1))
            tc_loss = (D_z[:, :1] - D_z[:, 1:]).mean()
            loss = recon_loss + self.beta * kld_normal + self.gamma * kld_laplace + self.sigma*tc_loss
            self.log("train_elbo_loss", loss)
            self.log("train_recon_loss", recon_loss)
            self.log("train_kld_normal", kld_normal)
            self.log("train_kld_laplace", kld_laplace)
            self.log("v_tc_loss", tc_loss)
            return loss

        # Discriminator training
        if optimizer_idx == 1:
            for p in self.discriminator.parameters():
                p.requires_grad = True
            residuals = residuals.detach()
            D_z = self.discriminator(residuals.contiguous().view(batch_size, -1))
            # Permute the other data batch
            ones = torch.ones(batch_size, dtype=torch.long).to(x.device)
            zeros = torch.zeros(batch_size, dtype=torch.long).to(x.device)
            zs_perm, _, _ = self.forward(batch['s2'])
            zs_perm = zs_perm.reshape(batch_size, length, self.z_dim)
            residuals_perm, _ = self.transition_prior(zs_perm)
            residuals_perm = permute_dims(residuals_perm.contiguous().view(batch_size, -1)).detach()
            D_z_pperm = self.discriminator(residuals_perm)
            D_tc_loss = 0.5*(F.cross_entropy(D_z, zeros) + F.cross_entropy(D_z_pperm, ones))            
            self.log("d_tc_loss", D_tc_loss)
            return D_tc_loss

    def validation_step(self, batch, batch_idx, verbose=False):
        if verbose:
            print(f'batch_idx={batch_idx}')
        x = batch['s1']['xt'] if self.ground_truth else batch['s1']
        batch_size, length, _ = x.shape
        sum_log_abs_det_jacobians = 0
        x_flat = x.view(-1, self.input_dim)
        # Inference
        ft = self.enc(x_flat)
        ft = ft.view(batch_size, length, -1)
        zs, mus, logvars = self.inference(ft)
        zs_flat = zs.contiguous().view(-1, self.z_dim)
        x_recon = self.dec(zs_flat)
        
        # Reshape to time-series format
        x_recon = x_recon.view(batch_size, length, self.input_dim)
        mus = mus.reshape(batch_size, length, self.z_dim)
        logvars  = logvars.reshape(batch_size, length, self.z_dim)
        zs = zs.reshape(batch_size, length, self.z_dim)

        # VAE ELBO loss: recon_loss + kld_loss
        recon_loss = self.reconstruction_loss(x[:,:self.lag], x_recon[:,:self.lag], self.decoder_dist) + \
        (self.reconstruction_loss(x[:,self.lag:], x_recon[:,self.lag:], self.decoder_dist))/(length-self.lag)
        q_dist = D.Normal(mus, torch.exp(logvars / 2))
        log_qz = q_dist.log_prob(zs)
        # Past KLD
        p_dist = D.Normal(torch.zeros_like(mus[:,:self.lag]), torch.ones_like(logvars[:,:self.lag]))
        log_pz_normal = torch.sum(torch.sum(p_dist.log_prob(zs[:,:self.lag]),dim=-1),dim=-1)
        log_qz_normal = torch.sum(torch.sum(log_qz[:,:self.lag],dim=-1),dim=-1)
        kld_normal = log_qz_normal - log_pz_normal
        kld_normal = kld_normal.mean()
        # Future KLD
        log_qz_laplace = log_qz[:,self.lag:]
        residuals, logabsdet = self.transition_prior(zs)
        sum_log_abs_det_jacobians = sum_log_abs_det_jacobians + logabsdet
        es, logabsdet = self.spline(residuals.contiguous().view(-1, self.z_dim))
        es = es.reshape(batch_size, length-self.lag, self.z_dim)
        logabsdet = torch.sum(logabsdet.reshape(batch_size,length-self.lag), dim=1)
        sum_log_abs_det_jacobians = sum_log_abs_det_jacobians + logabsdet
        log_pz_laplace = torch.sum(self.base_dist.log_prob(es), dim=1) + sum_log_abs_det_jacobians
        kld_laplace = (torch.sum(torch.sum(log_qz_laplace,dim=-1),dim=-1) - log_pz_laplace) / (length-self.lag)
        kld_laplace = kld_laplace.mean()
        
        loss = recon_loss + self.beta * kld_normal + self.gamma * kld_laplace

        # Compute Mean Correlation Coefficient (MCC)
        # import pdb; pdb.set_trace()
        if self.ground_truth:
            zt_recon = mus.view(-1, self.z_dim).T.detach().cpu().numpy()
            zt_true = batch['s1']["yt"].view(-1, self.z_dim).T.detach().cpu().numpy()
            mcc = compute_mcc(zt_recon, zt_true, self.correlation)
            self.log("val_mcc", mcc) 
        self.log("val_elbo_loss", loss)
        self.log("val_recon_loss", recon_loss)
        self.log("val_kld_normal", kld_normal)
        self.log("val_kld_laplace", kld_laplace)

        return loss
    
    def configure_optimizers(self):
        opt_v = torch.optim.AdamW(filter(lambda p: p.requires_grad, self.parameters()), lr=self.lr, betas=(0.9, 0.999), weight_decay=0.0001)
        opt_d = torch.optim.SGD(filter(lambda p: p.requires_grad, self.discriminator.parameters()), lr=self.lr/2)
        # scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, gamma=0.99)
        return [opt_v, opt_d], []


class LPAD_flocking(pl.LightningModule):
    def __init__(
        self,
        input_dim,
        length,
        z_dim, 
        lag,
        hidden_dim=128,
        bound=5,
        count_bins=8,
        order='linear',
        lr=1e-4,
        beta=0.0025,
        gamma=0.0075,
        sigma=1e-6,
        bias=False,
        use_warm_start=False,
        spline_pth=None,
        decoder_dist='gaussian',
        correlation='Pearson',
        ground_truth=True,
        val_bs=128
    ):
        super().__init__()
        self.z_dim = z_dim
        self.lag = lag
        self.input_dim = input_dim
        self.lr = lr
        self.lag = lag
        self.length = length
        self.beta = beta
        self.gamma = gamma
        self.sigma = sigma
        self.correlation = correlation
        self.decoder_dist = decoder_dist
        self.hidden_dim = hidden_dim
        self.enc = MLPEncoder(latent_size=z_dim,
                              input_dim=input_dim,
                              num_layers=2, 
                              hidden_dim=hidden_dim)
        self.dec = MLPDecoder(latent_size=z_dim,
                              output_dim=input_dim,
                              num_layers=2,
                              hidden_dim=hidden_dim)
        self.rnn = nn.GRU(input_size=z_dim, 
                          hidden_size=hidden_dim, 
                          num_layers=1, 
                          batch_first=True, 
                          bidirectional=True)
        self.net = Inference(lag=lag,
                             z_dim=z_dim, 
                             hidden_dim=hidden_dim, 
                             num_layers=1)
        self.transition_prior = prior(lags=lag,
                                      latent_size=z_dim)
        self.spline = ComponentWiseSpline(input_dim=z_dim,
                                          bound=bound,
                                          count_bins=count_bins,
                                          order=order)

        if use_warm_start:
            self.spline.load_state_dict(torch.load(spline_pth, 
                                        map_location=torch.device('cpu')))
            print("Load pretrained spline flow", flush=True)
        
        self.discriminator = Discriminator(z_dim = z_dim*self.length)

        # base distribution for calculation of log prob under the model
        self.register_buffer('base_dist_mean', torch.zeros(self.z_dim))
        self.register_buffer('base_dist_var', torch.eye(self.z_dim))

        self.ground_truth = ground_truth
        self.val_bs = val_bs
        self.intv_mat = torch.zeros((z_dim, length + lag))
        self.batch_intv_mat = torch.zeros((z_dim, val_bs + length + lag - 1))
        self.prop_lag = 1
        self.intv_prop_mat = torch.zeros((self.prop_lag * z_dim, z_dim))
        self.mat_val = torch.ones((1,))
        self.lat_logits = torch.zeros((self.z_dim,))
    
    @property
    def base_dist(self):
        return D.MultivariateNormal(self.base_dist_mean, self.base_dist_var)

    def inference(self, ft, random_sampling=True, intv=False, bidx=0, tidx=0, lidx=0, noise_scale=0.1, plus=1, hard=False, hard_val=0, fix_add=False, fix_val=0, tstart=0, tend=0, stack=False, vstart=0, vend=1):
        output, h_n = self.rnn(ft)
        batch_size, length, _ = output.shape
        zs, mus, logvars = [], [], []
        for tau in range(self.lag):
            zs.append(torch.ones((batch_size, self.z_dim), device=output.device))
        add_val = torch.linspace(vstart, vend, steps=batch_size, device=output.device) if stack else None
        for t in range(length):
            mid = torch.cat(zs[-self.lag:], dim=1) # (batch, lag*z_dim)
            inputs = torch.cat([mid, output[:,t,:]], dim=1)  # (batch, lag*z_dim+2*hidden_dim)
            distributions = self.net(inputs)
            mu = distributions[:, :self.z_dim]
            logvar = distributions[:, self.z_dim:]
            zt = self.reparameterize(mu, logvar, random_sampling)
            if not stack:
                if intv and (t == tidx or (tidx == -1 and t >= tstart and t <= tend)):
                    if not hard:
                        if not fix_add:
                            zt[bidx, lidx] += plus * torch.distributions.Laplace(0, noise_scale).sample()
                        else:
                            zt[bidx, lidx] += fix_val
                    else:
                        zt[bidx, lidx] = hard_val
            elif t >= tstart and t <= tend:
                zt[:, lidx] += add_val
            zs.append(zt)
            mus.append(mu)
            logvars.append(logvar)

        zs = torch.squeeze(torch.stack(zs, dim=1))
        zs = zs[:,self.lag:]
        mus = torch.squeeze(torch.stack(mus, dim=1))
        logvars = torch.squeeze(torch.stack(logvars, dim=1))
        return zs, mus, logvars
    
    def reparameterize(self, mean, logvar, random_sampling=True):
        if random_sampling:
            eps = torch.randn_like(logvar)
            std = torch.exp(0.5*logvar)
            z = mean + eps*std
            return z
        else:
            return mean
        
    def reconstruction_loss(self, x, x_recon, distribution):
        batch_size = x.size(0)
        assert batch_size != 0

        if distribution == 'bernoulli':
            recon_loss = F.binary_cross_entropy_with_logits(
                x_recon, x, size_average=False).div(batch_size)

        elif distribution == 'gaussian':
            recon_loss = F.mse_loss(x_recon, x, size_average=False).div(batch_size)

        elif distribution == 'sigmoid_gaussian':
            x_recon = F.sigmoid(x_recon)
            recon_loss = F.mse_loss(x_recon, x, size_average=False).div(batch_size)

        return recon_loss

    def init_intv_mat(self):
        self.intv_mat = nn.Parameter(self.intv_mat)
        # nn.init.kaiming_uniform_(self.intv_mat, a=math.sqrt(5))
        nn.init.constant_(self.intv_mat, 0)
        self.batch_intv_mat = nn.Parameter(self.batch_intv_mat, requires_grad=True)
        # nn.init.kaiming_uniform_(self.batch_intv_mat, a=math.sqrt(5))
        nn.init.constant_(self.batch_intv_mat, 0)
        # self.intv_prop_mat = nn.Parameter(self.intv_prop_mat, requires_grad=True)
        # self.intv_prop_mat.data = self.net.f1.weight.data[:8, :].T.detach()
        self.intv_prop_mat = nn.Parameter(self.intv_prop_mat, requires_grad=True)
        # nn.init.kaiming_uniform_(self.intv_prop_mat, a=math.sqrt(5))
        nn.init.constant_(self.intv_prop_mat, 0)
        self.mat_val = nn.Parameter(self.mat_val, requires_grad=True)
        # self.lat_logits = nn.Parameter(self.lat_logits, requires_grad=True)
        # nn.init.constant_(self.lat_logits, 1 / self.z_dim)
        self.lat_logits = nn.Parameter((torch.cat([torch.ones((self.z_dim - 1,)), torch.tensor([1.0])]) / self.z_dim).to(self.batch_intv_mat.device), requires_grad=True)

    
    def inference_with_intv(self, ft, random_sampling=True):
        output, h_n = self.rnn(ft)
        batch_size, length, _ = output.shape
        zs, mus, logvars = [], [], []
        for tau in range(self.lag):
            zs.append(torch.ones((batch_size, self.z_dim), device=output.device))
        for t in range(length):
            mid = torch.cat(zs[-self.lag:], dim=1) # (batch, lag*z_dim)
            inputs = torch.cat([mid, output[:,t,:]], dim=1)  # (batch, lag*z_dim+2*hidden_dim)
            distributions = self.net(inputs)
            mu = distributions[:, :self.z_dim]
            logvar = distributions[:, self.z_dim:]
            zt = self.reparameterize(mu, logvar, random_sampling)
            zt += self.intv_mat[:, t].unsqueeze(0).repeat(batch_size, 1)
            zs.append(zt)
            mus.append(mu)
            logvars.append(logvar)
        zs = torch.squeeze(torch.stack(zs, dim=1))
        if zs.dim() == 2:
            zs = zs.unsqueeze(0)
        zs = zs[:,self.lag:]
        mus = torch.squeeze(torch.stack(mus, dim=1))
        logvars = torch.squeeze(torch.stack(logvars, dim=1))
        return zs, mus, logvars

    def forward_with_only_intv(self, mask=-1):
        # softmax_mat = torch.softmax(self.batch_intv_mat, dim=0) * self.mat_val
        batch_size = self.val_bs
        # cur_tau = 0.1
        # y_soft = F.gumbel_softmax(self.lat_logits, tau=cur_tau, hard=False)
        # y_hard = F.gumbel_softmax(self.lat_logits, tau=cur_tau, hard=True)
        # lat_choice = (y_hard - y_soft).detach() + y_soft
        # lat_mask = lat_choice.unsqueeze(1).repeat(1, self.batch_intv_mat.shape[1])
        # softmax_mat = self.batch_intv_mat * lat_mask * self.mat_val
        softmax_mat = self.get_softmax_mat()
        if mask >= 0:
            softmax_mat[mask, :] = 0
        zs, mus, logvars = [], [], []
        for tau in range(self.lag):
            zs.append(torch.ones((batch_size, self.z_dim), device=self.batch_intv_mat.device))
        for t in range(self.length + self.lag):
            mid = torch.cat(zs[-self.lag:], dim=1)
            # if mask >= 0:
            #     for j in range(self.lag):
            #         mid[:, self.z_dim * j + mask] = 0
            inputs = torch.cat([mid, torch.zeros((batch_size, 2 * self.hidden_dim), device=self.batch_intv_mat.device)], dim=1)
            distributions = self.net(inputs)
            mu = distributions[:, :self.z_dim]
            logvar = distributions[:, self.z_dim:]
            zt = self.reparameterize(mu, logvar, random_sampling=False)
            # zt += self.batch_intv_mat[:, t: t + batch_size].T
            # assert softmax_mat[:, t: t + batch_size].sum() < 0.01
            zt += softmax_mat[:, t: t + batch_size].T
            zs.append(zt)
            mus.append(mu)
            logvars.append(logvar)
        zs = torch.squeeze(torch.stack(zs, dim=1))
        if zs.dim() == 2:
            zs = zs.unsqueeze(0)
        zs = zs[:,self.lag:]
        mus = torch.squeeze(torch.stack(mus, dim=1))
        logvars = torch.squeeze(torch.stack(logvars, dim=1))
        zs_flat = zs.contiguous().view(-1, self.z_dim)
        x_recon_tensor = self.dec(zs_flat).view(batch_size, self.length + self.lag, self.input_dim)
        return x_recon_tensor

    def inference_with_batch_intv(self, ft, random_sampling=True, cur_tau=0, sel=0, mask=-1):
        output, h_n = self.rnn(ft)
        batch_size, length, _ = output.shape
        zs, mus, logvars = [], [], []
        zscopy = []
        softmax_mat = torch.softmax(self.batch_intv_mat, dim=0) * self.mat_val
        # if cur_tau >= 0:
        #     y_soft = F.gumbel_softmax(self.lat_logits, tau=cur_tau, hard=False)
        #     # y_hard = F.gumbel_softmax(self.lat_logits, tau=cur_tau, hard=True)
        #     # lat_choice = (y_hard - y_soft).detach() + y_soft
        #     lat_choice = y_soft
        #     lat_mask = lat_choice.unsqueeze(1).repeat(1, self.batch_intv_mat.shape[1])
        #     softmax_mat = self.batch_intv_mat * lat_mask * self.mat_val
        # elif cur_tau == -1:
        #     softmax_mat = self.get_softmax_mat()
        # else:
        #     lat_choice = (self.lat_logits == self.lat_logits[sel]).float()
        #     lat_mask = lat_choice.unsqueeze(1).repeat(1, self.batch_intv_mat.shape[1])
        #     softmax_mat = self.batch_intv_mat * lat_mask * self.mat_val
        # if mask >= 0:
        #     softmax_mat[mask, :] = 0
        # import pdb; pdb.set_trace()
        for tau in range(self.lag):
            zs.append(torch.ones((batch_size, self.z_dim), device=output.device))
        for tau in range(self.lag):
            zscopy.append(torch.ones((batch_size, self.z_dim), device=output.device))
        # for tau in range(self.lag):
        #     intvs.append(torch.zeros((batch_size, self.z_dim), device=output.device))
            # zs.append(torch.zeros((batch_size, self.z_dim), device=output.device))
        for t in range(length):
            mid = torch.cat(zs[-self.lag:], dim=1) # (batch, lag*z_dim)
            # if mask >= 0:
            #     for j in range(self.lag):
            #         mid[:, self.z_dim * j + mask] = 0
            inputs = torch.cat([mid, output[:,t,:]], dim=1)  # (batch, lag*z_dim+2*hidden_dim)
            distributions = self.net(inputs)
            mu = distributions[:, :self.z_dim]
            logvar = distributions[:, self.z_dim:]
            zt = self.reparameterize(mu, logvar, random_sampling)
            midcopy = torch.cat(zscopy[-self.lag:], dim=1)
            inputscopy = torch.cat([midcopy, output[:,t,:]], dim=1)
            distributionscopy = self.net(inputscopy)
            mucopy = distributionscopy[:, :self.z_dim]
            logvarcopy = distributionscopy[:, self.z_dim:]
            ztcopy = self.reparameterize(mucopy, logvarcopy, random_sampling)
            # import pdb; pdb.set_trace()
            # zt += self.batch_intv_mat[:, t: t + batch_size].T
            zt += softmax_mat[:, t: t + batch_size].T
            if mask >= 0:
                zt[:, mask] = ztcopy[:, mask]
            # intv = torch.matmul(torch.cat(intvs[-self.lag:], dim=1), self.net.f1.weight)[:, :self.z_dim]
            # intv += softmax_mat[:, t: t + batch_size].T
            # if mask >= 0:
            #     intv[:, mask] = 0 
            # assert intv.mean() < 0.01
            zs.append(zt)
            zscopy.append(ztcopy)
            mus.append(mu)
            logvars.append(logvar)
            # intvs.append(intv)
        zs = torch.squeeze(torch.stack(zs, dim=1))
        zscopy = torch.squeeze(torch.stack(zscopy, dim=1))
        # intvs = torch.squeeze(torch.stack(intvs, dim=1))
        if zs.dim() == 2:
            zs = zs.unsqueeze(0)
        zs = zs[:,self.lag:]
        zscopy = zscopy[:,self.lag:]
        # intvs = intvs[:,self.lag:]
        # zs += intvs
        mus = torch.squeeze(torch.stack(mus, dim=1))
        # mus += intvs
        logvars = torch.squeeze(torch.stack(logvars, dim=1))
        return zs, mus, logvars


    def inference_with_prop_intv(self, ft, random_sampling=True, cur_tau=0, sel=0):
        output, h_n = self.rnn(ft)
        batch_size, length, _ = output.shape
        zs, mus, logvars, intvs = [], [], [], []
        # softmax_mat = torch.softmax(self.batch_intv_mat, dim=0) * self.mat_val
        # softmax_mat = self.batch_intv_mat * self.mat_val
        if cur_tau >= 0:
            y_soft = F.gumbel_softmax(self.lat_logits, tau=cur_tau, hard=False)
            y_hard = F.gumbel_softmax(self.lat_logits, tau=cur_tau, hard=True)
            lat_choice = (y_hard - y_soft).detach() + y_soft
            lat_mask = lat_choice.unsqueeze(1).repeat(1, self.batch_intv_mat.shape[1])
            softmax_mat = self.batch_intv_mat * lat_mask * self.mat_val
        elif cur_tau == -1:
            softmax_mat = self.get_softmax_mat()
        else:
            lat_choice = (self.lat_logits == self.lat_logits[sel]).float()
            lat_mask = lat_choice.unsqueeze(1).repeat(1, self.batch_intv_mat.shape[1])
            softmax_mat = self.batch_intv_mat * lat_mask * self.mat_val
        for tau in range(self.lag):
            zs.append(torch.ones((batch_size, self.z_dim), device=output.device))
        for tau in range(self.prop_lag):
            intvs.append(torch.ones((batch_size, self.z_dim), device=output.device))
        for t in range(length):
            mid = torch.cat(zs[-self.lag:], dim=1) # (batch, lag*z_dim)
            inputs = torch.cat([mid, output[:,t,:]], dim=1)  # (batch, lag*z_dim+2*hidden_dim)
            distributions = self.net(inputs)
            mu = distributions[:, :self.z_dim]
            logvar = distributions[:, self.z_dim:]
            zt = self.reparameterize(mu, logvar, random_sampling)
            # import pdb; pdb.set_trace()
            # zt += self.batch_intv_mat[:, t: t + batch_size].T
            intv = torch.matmul(torch.cat(intvs[-self.prop_lag:], dim=1), self.intv_prop_mat) + softmax_mat[:, t: t + batch_size].T
            zs.append(zt)
            mus.append(mu)
            logvars.append(logvar)
            intvs.append(intv)
        zs = torch.squeeze(torch.stack(zs, dim=1))
        intvs = torch.squeeze(torch.stack(intvs, dim=1))
        zs = zs[:,self.lag:]
        intvs = intvs[:,self.prop_lag:]
        zs += intvs
        mus = torch.squeeze(torch.stack(mus, dim=1))
        mus += intvs
        logvars = torch.squeeze(torch.stack(logvars, dim=1))
        return zs, mus, logvars


    def forward_with_only_prop_intv(self):
        # output, h_n = self.rnn(ft)
        # batch_size, length, _ = output.shape
        batch_size = self.val_bs
        # softmax_mat = torch.softmax(self.batch_intv_mat, dim=0) * self.mat_val
        # softmax_mat = self.batch_intv_mat * self.mat_val
        # cur_tau = 0.1
        # y_soft = F.gumbel_softmax(self.lat_logits, tau=cur_tau, hard=False)
        # y_hard = F.gumbel_softmax(self.lat_logits, tau=cur_tau, hard=True)
        # lat_choice = (y_hard - y_soft).detach() + y_soft
        # lat_mask = lat_choice.unsqueeze(1).repeat(1, self.batch_intv_mat.shape[1])
        # softmax_mat = self.batch_intv_mat * lat_mask * self.mat_val
        softmax_mat = self.get_softmax_mat()
        zs, mus, logvars, intvs = [], [], [], []
        for tau in range(self.lag):
            zs.append(torch.ones((batch_size, self.z_dim), device=self.batch_intv_mat.device))
        for tau in range(self.prop_lag):
            intvs.append(torch.ones((batch_size, self.z_dim), device=self.batch_intv_mat.device))
        for t in range(self.length + self.lag):
            mid = torch.cat(zs[-self.lag:], dim=1) # (batch, lag*z_dim)
            inputs = torch.cat([mid, torch.zeros((batch_size, 2 * self.hidden_dim), device=self.batch_intv_mat.device)], dim=1)  # (batch, lag*z_dim+2*hidden_dim)
            distributions = self.net(inputs)
            mu = distributions[:, :self.z_dim]
            logvar = distributions[:, self.z_dim:]
            zt = self.reparameterize(mu, logvar, False)
            # import pdb; pdb.set_trace()
            # zt += self.batch_intv_mat[:, t: t + batch_size].T
            intv = torch.matmul(torch.cat(intvs[-self.prop_lag:], dim=1), self.intv_prop_mat) + softmax_mat[:, t: t + batch_size].T
            zs.append(zt)
            mus.append(mu)
            logvars.append(logvar)
            intvs.append(intv)
        zs = torch.squeeze(torch.stack(zs, dim=1))
        intvs = torch.squeeze(torch.stack(intvs, dim=1))
        intvs = intvs[:,self.prop_lag:]
        zs = zs[:,self.lag:]
        zs += intvs
        mus = torch.squeeze(torch.stack(mus, dim=1))
        mus += intvs
        logvars = torch.squeeze(torch.stack(logvars, dim=1))
        zs_flat = zs.contiguous().view(-1, self.z_dim)
        x_recon_tensor = self.dec(zs_flat).view(batch_size, self.length + self.lag, self.input_dim)
        return x_recon_tensor


    def get_softmax_mat(self):
        # cur_tau = 0.1
        # y_soft = F.gumbel_softmax(self.lat_logits, tau=cur_tau, hard=False)
        # y_hard = F.gumbel_softmax(self.lat_logits, tau=cur_tau, hard=True)
        # lat_choice = (y_hard - y_soft).detach() + y_soft

        # lat_choice = (self.lat_logits == torch.max(self.lat_logits)).float()
        # lat_mask = lat_choice.unsqueeze(1).repeat(1, self.batch_intv_mat.shape[1])
        # softmax_mat = self.batch_intv_mat * lat_mask * self.mat_val
        softmax_mat = torch.softmax(self.batch_intv_mat, dim=0) * self.mat_val
        return softmax_mat


    def get_intv_mat_after_prop(self, prop=True):
        # softmax_mat = torch.softmax(self.batch_intv_mat, dim=0) * self.mat_val
        # softmax_mat = self.batch_intv_mat * self.mat_val
        # cur_tau = 0.1
        # y_soft = F.gumbel_softmax(self.lat_logits, tau=cur_tau, hard=False)
        # y_hard = F.gumbel_softmax(self.lat_logits, tau=cur_tau, hard=True)
        # lat_choice = (y_hard - y_soft).detach() + y_soft
        # lat_mask = lat_choice.unsqueeze(1).repeat(1, self.batch_intv_mat.shape[1])
        # softmax_mat = self.batch_intv_mat * lat_mask * self.mat_val
        softmax_mat = self.get_softmax_mat()
        intv_mat_after_prop = softmax_mat.clone()
        if prop:
            for i in range(self.prop_lag, self.batch_intv_mat.shape[1]):
                # import pdb; pdb.set_trace()
                intv_mat_after_prop[:, i] += torch.matmul(intv_mat_after_prop[:, i - self.prop_lag: i].flatten(), self.intv_prop_mat)
        else:
            for i in range(self.lag, self.batch_intv_mat.shape[1]):
                intv_mat_after_prop[:, i] += self.net.f1(intv_mat_after_prop[:, i - self.lag: i].flatten())[:self.z_dim]
        return intv_mat_after_prop



    def forward_with_intv(self, batch, batch_intv=False, prop=False, cur_tau=0, sel=0, mask=-1):
        x = batch['xt'] if self.ground_truth else batch
        batch_size, length, _ = x.shape
        x_flat = x.view(-1, self.input_dim)
        ft = self.enc(x_flat)
        ft = ft.view(batch_size, length, -1)
        zs, mus, logvars = self.inference_with_intv(ft, random_sampling=False) if not batch_intv else (self.inference_with_batch_intv(ft, random_sampling=False, cur_tau=cur_tau, sel=sel, mask=mask) if not prop else self.inference_with_prop_intv(ft, random_sampling=False, cur_tau=cur_tau))
        return zs, mus, logvars

    def forward(self, batch, intv=False, **kwargs):
        x = batch['xt'] if self.ground_truth else batch
        batch_size, length, _ = x.shape
        x_flat = x.view(-1, self.input_dim)
        ft = self.enc(x_flat)
        ft = ft.view(batch_size, length, -1)
        zs, mus, logvars = self.inference(ft, intv=intv, **kwargs)
        return zs, mus, logvars
    
    def training_step(self, batch, batch_idx, optimizer_idx, verbose=False):
        if verbose:
            print(f'batch_idx={batch_idx}')
        x = batch['s1']['xt'] if self.ground_truth else batch['s1']
        batch_size, length, _ = x.shape
        sum_log_abs_det_jacobians = 0
        x_flat = x.view(-1, self.input_dim)
        ft = self.enc(x_flat)
        ft = ft.view(batch_size, length, -1)
        zs, mus, logvars = self.inference(ft)
        zs_flat = zs.contiguous().view(-1, self.z_dim)
        x_recon = self.dec(zs_flat)

        x_recon = x_recon.view(batch_size, length, self.input_dim)
        mus = mus.reshape(batch_size, length, self.z_dim)
        logvars  = logvars.reshape(batch_size, length, self.z_dim)
        zs = zs.reshape(batch_size, length, self.z_dim)

        recon_loss = self.reconstruction_loss(x[:,:self.lag], x_recon[:,:self.lag], self.decoder_dist) + \
        (self.reconstruction_loss(x[:,self.lag:], x_recon[:,self.lag:], self.decoder_dist))/(length-self.lag)
        q_dist = D.Normal(mus, torch.exp(logvars / 2))
        log_qz = q_dist.log_prob(zs)
        # Past KLD
        p_dist = D.Normal(torch.zeros_like(mus[:,:self.lag]), torch.ones_like(logvars[:,:self.lag]))
        log_pz_normal = torch.sum(torch.sum(p_dist.log_prob(zs[:,:self.lag]),dim=-1),dim=-1)
        log_qz_normal = torch.sum(torch.sum(log_qz[:,:self.lag],dim=-1),dim=-1)
        kld_normal = log_qz_normal - log_pz_normal
        kld_normal = kld_normal.mean()
        # Future KLD
        log_qz_laplace = log_qz[:,self.lag:]
        residuals, logabsdet = self.transition_prior(zs)
        sum_log_abs_det_jacobians = sum_log_abs_det_jacobians + logabsdet
        es, logabsdet = self.spline(residuals.contiguous().view(-1, self.z_dim))
        es = es.reshape(batch_size, length-self.lag, self.z_dim)
        logabsdet = torch.sum(logabsdet.reshape(batch_size,length-self.lag), dim=1)
        sum_log_abs_det_jacobians = sum_log_abs_det_jacobians + logabsdet
        log_pz_laplace = torch.sum(self.base_dist.log_prob(es), dim=1) + sum_log_abs_det_jacobians
        kld_laplace = (torch.sum(torch.sum(log_qz_laplace,dim=-1),dim=-1) - log_pz_laplace) / (length-self.lag)
        kld_laplace = kld_laplace.mean()

        if optimizer_idx == 0:
            for p in self.discriminator.parameters():
                p.requires_grad = False
            D_z = self.discriminator(residuals.contiguous().view(batch_size, -1))
            tc_loss = (D_z[:, :1] - D_z[:, 1:]).mean()
            loss = recon_loss + self.beta * kld_normal + self.gamma * kld_laplace + self.sigma*tc_loss
            self.log("train_elbo_loss", loss)
            self.log("train_recon_loss", recon_loss)
            self.log("train_kld_normal", kld_normal)
            self.log("train_kld_laplace", kld_laplace)
            self.log("v_tc_loss", tc_loss)
            return loss
        
        # VAE training
        if optimizer_idx == 0:
            for p in self.discriminator.parameters():
                p.requires_grad = False
            D_z = self.discriminator(residuals.contiguous().view(batch_size, -1))
            tc_loss = (D_z[:, :1] - D_z[:, 1:]).mean()
            loss = recon_loss + self.beta * kld_normal + self.gamma * kld_laplace + self.sigma*tc_loss
            self.log("train_elbo_loss", loss)
            self.log("train_recon_loss", recon_loss)
            self.log("train_kld_normal", kld_normal)
            self.log("train_kld_laplace", kld_laplace)
            self.log("v_tc_loss", tc_loss)
            return loss

        # Discriminator training
        if optimizer_idx == 1:
            for p in self.discriminator.parameters():
                p.requires_grad = True
            residuals = residuals.detach()
            D_z = self.discriminator(residuals.contiguous().view(batch_size, -1))
            # Permute the other data batch
            ones = torch.ones(batch_size, dtype=torch.long).to(x.device)
            zeros = torch.zeros(batch_size, dtype=torch.long).to(x.device)
            zs_perm, _, _ = self.forward(batch['s2'])
            zs_perm = zs_perm.reshape(batch_size, length, self.z_dim)
            residuals_perm, _ = self.transition_prior(zs_perm)
            residuals_perm = permute_dims(residuals_perm.contiguous().view(batch_size, -1)).detach()
            D_z_pperm = self.discriminator(residuals_perm)
            D_tc_loss = 0.5*(F.cross_entropy(D_z, zeros) + F.cross_entropy(D_z_pperm, ones))            
            self.log("d_tc_loss", D_tc_loss)
            return D_tc_loss

    def validation_step(self, batch, batch_idx, verbose=False):
        if verbose:
            print(f'batch_idx={batch_idx}')
        x = batch['s1']['xt'] if self.ground_truth else batch['s1']
        batch_size, length, _ = x.shape
        sum_log_abs_det_jacobians = 0
        x_flat = x.view(-1, self.input_dim)
        # Inference
        ft = self.enc(x_flat)
        ft = ft.view(batch_size, length, -1)
        zs, mus, logvars = self.inference(ft)
        zs_flat = zs.contiguous().view(-1, self.z_dim)
        x_recon = self.dec(zs_flat)
        
        # Reshape to time-series format
        x_recon = x_recon.view(batch_size, length, self.input_dim)
        mus = mus.reshape(batch_size, length, self.z_dim)
        logvars  = logvars.reshape(batch_size, length, self.z_dim)
        zs = zs.reshape(batch_size, length, self.z_dim)

        # VAE ELBO loss: recon_loss + kld_loss
        recon_loss = self.reconstruction_loss(x[:,:self.lag], x_recon[:,:self.lag], self.decoder_dist) + \
        (self.reconstruction_loss(x[:,self.lag:], x_recon[:,self.lag:], self.decoder_dist))/(length-self.lag)
        q_dist = D.Normal(mus, torch.exp(logvars / 2))
        log_qz = q_dist.log_prob(zs)
        # Past KLD
        p_dist = D.Normal(torch.zeros_like(mus[:,:self.lag]), torch.ones_like(logvars[:,:self.lag]))
        log_pz_normal = torch.sum(torch.sum(p_dist.log_prob(zs[:,:self.lag]),dim=-1),dim=-1)
        log_qz_normal = torch.sum(torch.sum(log_qz[:,:self.lag],dim=-1),dim=-1)
        kld_normal = log_qz_normal - log_pz_normal
        kld_normal = kld_normal.mean()
        # Future KLD
        log_qz_laplace = log_qz[:,self.lag:]
        residuals, logabsdet = self.transition_prior(zs)
        sum_log_abs_det_jacobians = sum_log_abs_det_jacobians + logabsdet
        es, logabsdet = self.spline(residuals.contiguous().view(-1, self.z_dim))
        es = es.reshape(batch_size, length-self.lag, self.z_dim)
        logabsdet = torch.sum(logabsdet.reshape(batch_size,length-self.lag), dim=1)
        sum_log_abs_det_jacobians = sum_log_abs_det_jacobians + logabsdet
        log_pz_laplace = torch.sum(self.base_dist.log_prob(es), dim=1) + sum_log_abs_det_jacobians
        kld_laplace = (torch.sum(torch.sum(log_qz_laplace,dim=-1),dim=-1) - log_pz_laplace) / (length-self.lag)
        kld_laplace = kld_laplace.mean()
        
        loss = recon_loss + self.beta * kld_normal + self.gamma * kld_laplace

        # Compute Mean Correlation Coefficient (MCC)
        # import pdb; pdb.set_trace()
        if self.ground_truth:
            zt_recon = mus.view(-1, self.z_dim).T.detach().cpu().numpy()
            zt_true = batch['s1']["yt"].view(-1, self.z_dim).T.detach().cpu().numpy()
            mcc = compute_mcc(zt_recon, zt_true, self.correlation)
            self.log("val_mcc", mcc) 
        self.log("val_elbo_loss", loss)
        self.log("val_recon_loss", recon_loss)
        self.log("val_kld_normal", kld_normal)
        self.log("val_kld_laplace", kld_laplace)

        return loss
    
    def configure_optimizers(self):
        opt_v = torch.optim.AdamW(filter(lambda p: p.requires_grad, self.parameters()), lr=self.lr, betas=(0.9, 0.999), weight_decay=0.0001)
        opt_d = torch.optim.SGD(filter(lambda p: p.requires_grad, self.discriminator.parameters()), lr=self.lr/2)
        # scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, gamma=0.99)
        return [opt_v, opt_d], []