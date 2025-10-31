import math
from collections import defaultdict
import torch
from torch.optim.optimizer import Optimizer
import numpy as np
import scipy.ndimage

class Adam(Optimizer):
    r"""Implements Adam algorithm.

    It has been proposed in `Adam: A Method for Stochastic Optimization`_.

    Arguments:
        params (iterable): iterable of parameters to optimize or dicts defining
            parameter groups
        lr (float, optional): learning rate (default: 1e-3)
        betas (Tuple[float, float], optional): coefficients used for computing
            running averages of gradient and its square (default: (0.9, 0.999))
        eps (float, optional): term added to the denominator to improve
            numerical stability (default: 1e-8)
        weight_decay (float, optional): weight decay (L2 penalty) (default: 0)
        amsgrad (boolean, optional): whether to use the AMSGrad variant of this
            algorithm from the paper `On the Convergence of Adam and Beyond`_
            (default: False)

    .. _Adam\: A Method for Stochastic Optimization:
        https://arxiv.org/abs/1412.6980
    .. _On the Convergence of Adam and Beyond:
        https://openreview.net/forum?id=ryQu7f-RZ
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, svd=False, thres=1.001,
                 weight_decay=0, amsgrad=False):
        if not 0.0 <= lr:
            raise ValueError("Invalid learning rate: {}".format(lr))
        if not 0.0 <= eps:
            raise ValueError("Invalid epsilon value: {}".format(eps))
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(
                "Invalid beta parameter at index 0: {}".format(betas[0]))
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(
                "Invalid beta parameter at index 1: {}".format(betas[1]))
        defaults = dict(lr=lr, betas=betas, eps=eps,
                        weight_decay=weight_decay, amsgrad=amsgrad, svd=svd,
                        thres=thres)
        super(Adam, self).__init__(params, defaults)

        self.eigens = defaultdict(dict)
        self.transforms = defaultdict(dict)
        self.base = defaultdict(dict)
        self.base_trans = defaultdict(dict)
        


    def __setstate__(self, state):
        super(Adam, self).__setstate__(state)
        for group in self.param_groups:
            group.setdefault('amsgrad', False)
            group.setdefault('svd', False)

    def step(self, closure=None):
        """Performs a single optimization step.

        Arguments:
            closure (callable, optional): A closure that reevaluates the model
                and returns the loss.
        """



        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            svd = group['svd']  #T F F
            for p in group['params']:
                if p.grad is None:
                    # print(f"{p.shape} do not have grad type.")
                    continue
                grad = p.grad.data
                if grad.is_sparse:
                    raise RuntimeError(
                        'Adam does not support sparse gradients, please consider SparseAdam instead')

                update = self.get_update(group, grad, p)
                if svd and len(self.transforms) > 0 and len(self.base_trans) > 0:
                    if abs(self.cos_sim(update, self.base_trans[p])) > 0.707:

                        if len(update.shape) == 4:
                            # the transpose of the manuscript
                            g1 = torch.mm(update.view(update.size(
                                0), -1), self.transforms[p]).view_as(update)
                            g2  = update - g1
                            Q = self.cos_sim_Q(g2, self.base[p], method='-soft_mask', beta=5)
                            tran = torch.mm(torch.mm(self.base[p], torch.mm(Q,Q)), self.base[p].transpose(1, 0))
                            trans  = tran / torch.norm(tran)
                            g2 = torch.mm(update.view(update.size(
                                0), -1), trans).view_as(update)
                        
                        else:
                            g1 = torch.mm(update, self.transforms[p])
                            g2  = update - g1
                            Q = self.cos_sim_Q(g2, self.base[p], method='-soft_mask', beta=5)
                            tran = torch.mm(torch.mm(self.base[p], torch.mm(Q,Q)), self.base[p].transpose(1, 0))
                            trans  = tran / torch.norm(tran)
                            g2 = torch.mm(update,trans)
                        update_ = g1 + g2
                    else:
                        if len(update.shape) == 4:
                            # the transpose of the manuscript
                            update_ = torch.mm(update.view(update.size(
                                0), -1), self.transforms[p]).view_as(update)
                        
                        else:
                            update_ = torch.mm(update, self.transforms[p])


                        
                else:
                    update_ = update
                p.data.add_(update_)
        return loss

    def get_transforms(self):
        for group in self.param_groups:
            svd = group['svd']
            if svd is False:
                continue
            for p in group['params']:
                # if p.grad is None:
                #     continue





                thres = group['thres']
                nonzero = self.eigens[p]['eigen_value'][self.eigens[p]['eigen_value'] != 0]  
                min_nonzero = nonzero.min() if nonzero.numel() > 0 else None  
                ind = self.eigens[p]['eigen_value'] <= min_nonzero * thres
                ind_base = (self.eigens[p]['eigen_value'] > self.eigens[p]['eigen_value'][-1] * (thres/2)) & (self.eigens[p]['eigen_value'] <= self.eigens[p]['eigen_value'][-1] * (thres*2))
                if not ind_base.any():
                    true_indices = torch.nonzero(ind, as_tuple=False)
                    if true_indices.numel() > 0:
                        first_true_idx = true_indices[0].item()
                        substitute_idx = max(first_true_idx - 1, 0) 
                        ind_base[substitute_idx] = True
                ind_base_1 = (self.eigens[p]['eigen_value'] > self.eigens[p]['eigen_value'][-1] * thres)
                print('reserving basis {}/{};  ind[-1] {},cond: {}, radio:{}'.format(
                    ind.sum(), self.eigens[p]['eigen_value'].shape[0],
                    self.eigens[p]['eigen_value'][-1],
                    self.eigens[p]['eigen_value'][0] /
                    self.eigens[p]['eigen_value'][-1],
                    self.eigens[p]['eigen_value'][ind].sum(
                    ) / self.eigens[p]['eigen_value'].sum()

                ))
                # GVV^T
                # get the columns
                basis = self.eigens[p]['eigen_vector'][:, ind]
                self.base[p] = self.eigens[p]['eigen_vector'][:, ind_base]
                basis_1 = self.eigens[p]['eigen_vector'][:, ind_base_1]
                transform = torch.mm(basis, basis.transpose(1, 0))
                transform_base = torch.mm(basis_1, basis_1.transpose(1, 0))
                self.transforms[p] = transform / torch.norm(transform)
                self.base_trans[p] = transform_base / torch.norm(transform_base)
                self.transforms[p].detach_()
                self.base[p].detach_()
                self.base_trans[p].detach_()

    def get_eigens(self, fea_in):
        for group in self.param_groups:
            svd = group['svd']
            if svd is False:
                continue
            for p in group['params']:
                # if p.grad is None:
                #     continue
                eigen = self.eigens[p]
                
                _, eigen_value, eigen_vector = torch.svd(fea_in[p], some=False)
                eigen['eigen_value'] = eigen_value
                eigen['eigen_vector'] = eigen_vector

    def get_update(self, group, grad, p):
        amsgrad = group['amsgrad']
        state = self.state[p]

        # State initialization
        if len(state) == 0:
            state['step'] = 0
            # Exponential moving average of gradient values
            state['exp_avg'] = torch.zeros_like(p.data)
            # Exponential moving average of squared gradient values
            state['exp_avg_sq'] = torch.zeros_like(p.data)
            if amsgrad:
                # Maintains max of all exp. moving avg. of sq. grad. values
                state['max_exp_avg_sq'] = torch.zeros_like(p.data)

        exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
        if amsgrad:
            max_exp_avg_sq = state['max_exp_avg_sq']
        beta1, beta2 = group['betas']

        state['step'] += 1

        if group['weight_decay'] != 0:
            grad.add_(group['weight_decay'], p.data)

        # Decay the first and second moment running average coefficient
        exp_avg.mul_(beta1).add_(1 - beta1, grad)
        exp_avg_sq.mul_(beta2).addcmul_(1 - beta2, grad, grad)
        if amsgrad:
            # Maintains the maximum of all 2nd moment running avg. till now
            torch.max(max_exp_avg_sq, exp_avg_sq, out=max_exp_avg_sq)
            # Use the max. for normalizing running avg. of gradient
            denom = max_exp_avg_sq.sqrt().add_(group['eps'])
        else:
            denom = exp_avg_sq.sqrt().add_(group['eps'])

        bias_correction1 = 1 - beta1 ** state['step']
        bias_correction2 = 1 - beta2 ** state['step']
        step_size = group['lr'] * \
            math.sqrt(bias_correction2) / bias_correction1
        update = - step_size * exp_avg / denom
        return update


    def cos_sim(self, a, b):
        if len(a.shape) == 4:
            b = torch.mm(a.view(a.size(0), -1), b).view_as(a)
        else:
            b = torch.mm(a, b)

        a_flat = a.flatten()
        b_flat = b.flatten()
        return torch.dot(a_flat,b_flat)/(torch.norm(a_flat)*torch.norm(b_flat)).item()
    

    def cos_sim_Q(self, a, b, method='linear', beta=10.0,  eps=1e-8):

        if len(a.shape) == 4:
            a = a.view(a.size(0), -1)


        a = a / (torch.norm(a, dim=1, keepdim=True) + eps)
        b = b / (torch.norm(b, dim=0, keepdim=True) + eps)

        cos_sim = torch.mm(a, b) 

        cos_sim_mean = torch.mean(cos_sim, dim=0)

        if method == 'linear':
            w = 1 - abs(cos_sim_mean) 
        elif method == 'soft_mask':
            w = torch.exp(-beta * (cos_sim_mean**2))
            w = w / (torch.sum(w) + eps) 
        elif method == '-soft_mask':
            w = torch.exp(-beta * (cos_sim_mean**2))
        else:
            raise ValueError(f"Unsupported method: {method}")

        Q = torch.diag(w)
        return Q

