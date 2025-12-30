import torch
import torch.nn as nn

class BN_Layer(nn.Module):
    def __init__(self, z_dim, tau, mu=True):
        super(BN_Layer, self).__init__()
        self.z_dim = z_dim
        self.tau = torch.tensor(tau)
        self.theta = torch.tensor(0.5, requires_grad=True)
        self.gamma1 = torch.sqrt(self.tau + (1 - self.tau) * torch.sigmoid(self.theta))
        self.gamma2 = torch.sqrt((1 - self.tau) * torch.sigmoid(-self.theta))
        self.bn = nn.BatchNorm1d(z_dim)
        self.bn.bias.requires_grad = False
        self.bn.weight.requires_grad = True
        if mu:
            with torch.no_grad():
                self.bn.weight.fill_(self.gamma1)
        else:
            with torch.no_grad():
                self.bn.weight.fill_(self.gamma2)
    
    def forward(self, x):  # x: [batch_size, z_dim]
        # import pdb; pdb.set_trace()
        return self.bn(x)