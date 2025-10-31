import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict
from .quantization import *


def extract_sub_trace(trace_dict, prefix):
    sub_trace = {}
    for key, value in trace_dict.items():
        if key.startswith(prefix):
            sub_key = key[len(prefix) + 1:] 
            sub_trace[sub_key] = value
    return sub_trace

class PreActBlock(nn.Module):
    '''Pre-activation version of the BasicBlock.'''
    expansion = 1
    def __init__(self, wbit,abit,in_planes, planes, stride=1, droprate=0):
        super(PreActBlock, self).__init__()


        conv3x3 = conv2d_Q_fn(w_bit = wbit)  
        self.act_q0 = activation_quantize_fn(a_bit = abit)
        self.act_q1 = activation_quantize_fn(a_bit = abit)

        self.act_q0_grad = None
        self.act_q1_grad = None

        
        def hook_fn_q0(module, grad_input, grad_output):
            self.act_q0_grad = grad_output[0]
        def hook_fn_q1(module, grad_input, grad_output):
            self.act_q1_grad = grad_output[0]

        self.act_q0.register_backward_hook(hook_fn_q0)
        self.act_q1.register_backward_hook(hook_fn_q1)

        self.bn1 = nn.BatchNorm2d(in_planes)

        self.conv1 = conv3x3(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.drop = nn.Dropout(p=droprate) if droprate > 0 else None
        self.bn2 = nn.BatchNorm2d(planes)

        self.conv2 = conv3x3(planes, planes,kernel_size=3, stride=1, padding=1, bias=False)

        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = conv3x3(in_planes, self.expansion*planes,kernel_size=1, stride=stride, bias=False)
            

    def forward(self, x, trace=None):
        trace_1 = trace.get('conv1.weight', None) if trace is not None else None
        trace_2 = trace.get('conv2.weight', None) if trace is not None else None
        trace_cut = trace.get('shortcut.weight', None) if trace is not None else None
        trace_q0 = trace.get('act_q0', None) if trace is not None else None
        trace_q1 = trace.get('act_q1', None) if trace is not None else None

        x = self.bn1(x)
        x = self.act_q0(x, trace=trace_q0)  
        out = F.relu(x)
        shortcut = self.shortcut(out,trace=trace_cut) if hasattr(self, 'shortcut') else x
        out = self.conv1(out, trace=trace_1)
        if self.drop is not None:
            out = self.drop(out)
        out = self.bn2(out)
        out = self.act_q1(out, trace=trace_q1) 
        out = self.conv2(F.relu(out),trace=trace_2)
        out += shortcut
        return out








class PreActResNet_cifar(nn.Module):
    
    def __init__(self, block,num_blocks,  wbit,abit,filters, num_classes=10, droprate=0):
    
        super(PreActResNet_cifar, self).__init__()
        self.in_planes = 16
        last_planes = filters[2]*block.expansion*2
        conv3x3 = conv2d_Q_fn(w_bit = wbit)
        self.conv1 = conv3x3(3, self.in_planes,kernel_size=3, stride=1, padding=1, bias=False)

        
        self.conv_h1 = conv3x3(32, 64,kernel_size=3, stride=2, padding=1, bias=False)
        self.stage1 = self._make_layer(
            block, wbit,abit,filters[0], num_blocks[0], stride=1, droprate=droprate)
        self.stage2 = self._make_layer(
            block, wbit,abit,filters[1], num_blocks[1], stride=2, droprate=droprate)
        self.stage3 = self._make_layer(
            block, wbit,abit,filters[2], num_blocks[2], stride=2, droprate=droprate)

        self.bn_last = nn.BatchNorm2d(last_planes)
        self.act_q0 = activation_quantize_fn(a_bit = abit)
        self.last = nn.Linear(last_planes, num_classes, bias=False)
        
        self.act_q0_grad = None
        def hook_fn_q0(module, grad_input, grad_output):
            self.act_q0_grad = grad_output[0]
        self.act_q0.register_backward_hook(hook_fn_q0)
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
                # m.bias.data.zero_()
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                init.kaiming_normal(m.weight)
                m.bias.data.zero_()
        """
    def _make_layer(self, block, wbit,abit,planes, num_blocks, stride, droprate):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(block(wbit,abit,self.in_planes, planes,stride, droprate))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def features(self, x, trace=defaultdict(list)):

        trace_conv1 = trace.get('conv1.weight', None) if len(trace)!=0 else None

        
        trace_h1 = trace.get('conv_h1.weight', None) if len(trace)!=0 else None



        out = self.conv1(x, trace=trace_conv1)
        out = self.stage_block_trace(out, self.stage1, 'stage1', trace)
        out = self.stage_block_trace(out, self.stage2, 'stage2', trace)

        
        h1 = self.conv_h1(out, trace=trace_h1)

        out = self.stage_block_trace(out, self.stage3, 'stage3', trace)

        
        
        return out, h1



    def stage_block_trace(self, x, stage, stage_name, trace):
        for i, block in enumerate(stage):
            if len(trace) != 0:
                block_trace = extract_sub_trace(trace, f'{stage_name}.{i}')
            else:
                block_trace = None
            x = block(x, trace=block_trace)
        return x


    def logits(self, x):
        x = self.last(x)
        return x

    def forward(self, x, trace=defaultdict(list)):


        trace_q0 = trace.get('main_act_q0', None) if len(trace)!=0 else None


        
        out, h1 = self.features(x, trace=trace)


        
        out = torch.cat([out,h1],dim=1)

        out = self.bn_last(out)
        out = self.act_q0(out, trace=trace_q0) 
        out = F.relu(out)


        out = F.avg_pool2d(out, 16)  
        out = self.logits(out.view(out.size(0), -1))

        return out
    

def resnet20():
    return PreActResNet_cifar(PreActBlock, [3,3,3], wbit = 4,abit=4, filters = [16,32,64],num_classes=10)
