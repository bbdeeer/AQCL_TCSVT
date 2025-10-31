import torch
import torch.nn as nn
import math

import torch.nn.functional as F
import os
import time
import numpy as np


def uniform_quantize(k,trace=None):
  class qfn(torch.autograd.Function):

    @staticmethod
    def forward(ctx, input):
      if k == 32:
        out = input
      elif k == 1:
        out = torch.sign(input)
      elif k == 2:
        if trace == 0 or trace is None:
            n = 2 ** k - 1
        else:
            n = 2 ** 4 - 1   
        out =  torch.round(input * n) / n
      else:
        l = input.min()
        u = input.max()
        if trace == 0 or trace is None:
          n = (u-l)/(2 ** k - 1)
        else:
          n = (u-l)/(2 ** 8 - 1)
        out =  torch.round((input-l) /n) * n +l
      return out

    @staticmethod
    def backward(ctx, grad_output):
      return grad_output.clone()

  return qfn().apply


class weight_quantize_fn(nn.Module):
  def __init__(self, w_bit):
    super(weight_quantize_fn, self).__init__()
    assert w_bit <= 8 or w_bit == 32
    self.w_bit = w_bit
    # self.uniform_q = uniform_quantize(k=w_bit)
    self.uniform_q = None
  
  def normalize(self, x, range_ = 2):
    new_s = range_ / 4
    m = torch.mean(x)
    s = torch.std(x)
    return (x - m) / s * new_s
    # return x
      
  def forward(self, x, trace=None):

    if self.w_bit == 32:
        weight_q = x
    elif self.w_bit == 1:
        E = torch.mean(torch.abs(x)).detach()
        weight_q = self.uniform_q(x / E) * E
    else:
        if self.w_bit == 2:
          x = self.normalize(x)
        self.uniform_q = uniform_quantize(k=self.w_bit, trace=trace)
        weight_q = self.uniform_q(x)
    return weight_q


class activation_quantize_fn(nn.Module):
    def __init__(self, a_bit):
        super(activation_quantize_fn, self).__init__()
        assert a_bit <= 8 or a_bit == 32
        self.a_bit = a_bit
        # self.uniform_q = uniform_quantize(k=a_bit)
        self.uniform_q = None
  
    def forward(self, x, trace=None):
        if self.a_bit == 32:
            activation_q = x
        else:
            self.uniform_q = uniform_quantize(k=self.a_bit, trace=trace)
            if self.a_bit == 2:
              activation_q = self.uniform_q(torch.clamp(x, 0, 1))
            else:
              activation_q = self.uniform_q(x)
        return activation_q


def conv2d_Q_fn(w_bit):
    class Conv2d_Q(nn.Conv2d):
        def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                    padding=0, dilation=1, groups=1, bias=True):
            super(Conv2d_Q, self).__init__(in_channels, out_channels, kernel_size, stride,
                                            padding, dilation, groups, bias)
            self.w_bit = w_bit
            self.quantize_fn = weight_quantize_fn(w_bit=w_bit)

        def forward(self, input, order=None, trace=None):
            weight_q = self.quantize_fn(self.weight, trace=trace)
            return F.conv2d(input, weight_q, self.bias, self.stride,
                        self.padding, self.dilation, self.groups)

    return Conv2d_Q
