# Adapted from CTR-GCN by Chen et al. (https://github.com/Uason-Chen/CTR-GCN), CC BY-NC 4.0.
import math
import importlib
import numpy as np
import torch
import torch.nn as nn
from torch.autograd import Variable
from typing import Optional

def import_class(name):
    """Import by full path, e.g. 'graph.interaction_graph.Graph'."""
    components = name.split('.')
    if len(components) < 2:
        raise ImportError(f"Invalid class path: {name}")
    module_path = '.'.join(components[:-1])
    class_name = components[-1]
    module = importlib.import_module(module_path)
    return getattr(module, class_name)

def conv_init(conv):
    if conv.weight is not None:
        nn.init.kaiming_normal_(conv.weight, mode='fan_out')
    if conv.bias is not None and isinstance(conv.bias, torch.Tensor):
        nn.init.constant_(conv.bias, 0)

def bn_init(bn, scale):
    nn.init.constant_(bn.weight, scale)
    nn.init.constant_(bn.bias, 0)

def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        if hasattr(m, 'weight'):
            nn.init.kaiming_normal_(m.weight, mode='fan_out')
        if hasattr(m, 'bias') and m.bias is not None and isinstance(m.bias, torch.Tensor):
            nn.init.constant_(m.bias, 0)
    elif classname.find('BatchNorm') != -1:
        if hasattr(m, 'weight') and m.weight is not None:
            m.weight.data.normal_(1.0, 0.02)
        if hasattr(m, 'bias') and m.bias is not None:
            m.bias.data.fill_(0)

def fit_A(Ai: torch.Tensor, V: int) -> torch.Tensor:
    """Crop/pad Ai to (V,V) safely."""
    Va = Ai.shape[-1]
    if Va == V:
        return Ai
    out = torch.zeros((V, V), device=Ai.device, dtype=Ai.dtype)
    vmin = min(V, Va)
    out[:vmin, :vmin] = Ai[:vmin, :vmin]
    return out

def fit_mask(mask: torch.Tensor, V: int) -> torch.Tensor:
    """Crop/pad a (V,V) boolean mask safely."""
    Vm = mask.shape[-1]
    if Vm == V:
        return mask
    out = torch.zeros((V, V), device=mask.device, dtype=torch.bool)
    vmin = min(V, Vm)
    out[:vmin, :vmin] = mask[:vmin, :vmin]
    return out

# ------------------- Temporal Conv -------------------
class TemporalConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dilation=1):
        super().__init__()
        pad = (kernel_size + (kernel_size - 1) * (dilation - 1) - 1) // 2
        self.conv = nn.Conv2d(in_channels, out_channels, (kernel_size, 1),
                              padding=(pad, 0), stride=(stride, 1), dilation=(dilation, 1))
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        return self.bn(self.conv(x))

class MultiScale_TemporalConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                 dilations=[1, 2, 3, 4], residual=True, residual_kernel_size=1):
        super().__init__()
        assert out_channels % (len(dilations) + 2) == 0
        self.num_branches = len(dilations) + 2
        branch_channels = out_channels // self.num_branches

        if type(kernel_size) != list:
            kernel_size = [kernel_size] * len(dilations)

        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, branch_channels, 1),
                nn.BatchNorm2d(branch_channels),
                nn.ReLU(inplace=True),
                TemporalConv(branch_channels, branch_channels, ks, stride=stride, dilation=d)
            ) for ks, d in zip(kernel_size, dilations)
        ])

        self.branches.append(nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, 1),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((3, 1), stride=(stride, 1), padding=(1, 0)),
            nn.BatchNorm2d(branch_channels)
        ))

        self.branches.append(nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, 1, stride=(stride, 1)),
            nn.BatchNorm2d(branch_channels)
        ))

        if not residual:
            self.residual = lambda x: 0
        elif (in_channels == out_channels) and (stride == 1):
            self.residual = lambda x: x
        else:
            self.residual = TemporalConv(in_channels, out_channels, residual_kernel_size, stride=stride)

        self.apply(weights_init)

    def forward(self, x):
        res = self.residual(x)
        out = torch.cat([b(x) for b in self.branches], dim=1)
        out += res
        return out

# ------------------- CTRGC -------------------
class CTRGC(nn.Module):
    def __init__(self, in_channels, out_channels, rel_reduction=8, mid_reduction=1,
                 inter_enable: bool = True, inter_gate: bool = True, inter_gamma_init: float = 0.0,
                 freeze_intra: bool = False, inter_gate_type: str = 'channel',
                 inter_reduction: int = 16):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.inter_enable = inter_enable
        self.inter_gate = inter_gate
        self.inter_gate_type = str(inter_gate_type).lower()
        self.inter_reduction = max(int(inter_reduction), 1)
        self.freeze_intra = freeze_intra
        if in_channels in [3, 9]:
            rel_channels = 8
        else:
            rel_channels = in_channels // rel_reduction

        self.conv1 = nn.Conv2d(in_channels, rel_channels, 1)
        self.conv2 = nn.Conv2d(in_channels, rel_channels, 1)
        self.conv3 = nn.Conv2d(in_channels, out_channels, 1)
        self.conv4 = nn.Conv2d(rel_channels, out_channels, 1)
        self.tanh = nn.Tanh()

        # Inter-person attention gating, applied only to the inter branch.
        # Gate shapes: joint [N,C,T,V], channel [N,C,1,1].
        if self.inter_gate and self.inter_enable:
            self.gate_act = nn.Sigmoid()
            if self.inter_gate_type in ('joint', 'scalar_joint'):
                gate_channels = 1 if self.inter_gate_type == 'scalar_joint' else out_channels
                self.gate_conv = nn.Conv2d(in_channels, gate_channels, kernel_size=1)
            elif self.inter_gate_type == 'channel':
                hidden_channels = max(out_channels // self.inter_reduction, 1)
                self.gate_fc1 = nn.Linear(out_channels, hidden_channels)
                self.gate_fc2 = nn.Linear(hidden_channels, out_channels)
            else:
                raise ValueError(
                    f"Unknown inter_gate_type={inter_gate_type}; expected 'joint', 'scalar_joint' or 'channel'"
                )
            # The joint gate has a learned scale per output channel.
            if self.inter_gate_type in ('joint', 'scalar_joint'):
                init = float(inter_gamma_init)
                self.inter_gamma = nn.Parameter(torch.full((gate_channels,), init))

        # A scalar factor to schedule how much inter-person message is used.
        self.register_buffer('inter_factor', torch.tensor(1.0, dtype=torch.float32),
                             persistent=self.inter_gate_type != 'scalar_joint')

        # Collect intermediate tensors only while capture is enabled.
        self.capture_attention = False
        self.last_attention_capture = None

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                conv_init(m)
            elif isinstance(m, nn.BatchNorm2d):
                bn_init(m, 1)

    def set_inter_factor(self, factor: float):
        with torch.no_grad():
            self.inter_factor.fill_(float(factor))

    def set_attention_capture(self, enabled: bool = True):
        """Store intermediate tensors during a forward pass."""
        self.capture_attention = bool(enabled)
        if not self.capture_attention:
            self.last_attention_capture = None

    def forward(self, x, A=None, alpha=1, inter_edge_mask: Optional[torch.Tensor] = None):
        # x: (N,C,T,V)
        x1, x2, x3 = self.conv1(x).mean(-2), self.conv2(x).mean(-2), self.conv3(x)
        x1 = self.tanh(x1.unsqueeze(-1) - x2.unsqueeze(-2))  # (N,rel,V,V)

        if A is not None:
            V = x1.shape[-1]
            A = fit_A(A, V).unsqueeze(0).unsqueeze(0)  # (1,1,V,V)
        else:
            A = 0

        dynamic_graph = self.conv4(x1) * alpha  # 计算动态图
        
        if inter_edge_mask is not None and self.freeze_intra:
            V_dyn = dynamic_graph.shape[-1]
            mask_dyn = fit_mask(inter_edge_mask.to(dynamic_graph.device), V_dyn)
            mask_dyn_f = mask_dyn.to(dtype=dynamic_graph.dtype).unsqueeze(0).unsqueeze(0)
            
            # mask_dyn_f 中，跨人边为 1，内部边为 0。
            # 乘以它之后，动态图中人体内部的边被强制清零，不再参与学习和更新。
            dynamic_graph = dynamic_graph * mask_dyn_f

        W = dynamic_graph + A  # (N,out,V,V)

        # No mask: fall back to standard CTRGC message passing
        if inter_edge_mask is None:
            return torch.einsum('ncuv,nctv->nctu', W, x3)

        V = W.shape[-1]
        mask = fit_mask(inter_edge_mask.to(W.device), V)
        mask_f = mask.to(dtype=W.dtype).unsqueeze(0).unsqueeze(0)  # (1,1,V,V)

        # Split intra-person and inter-person message passing
        W_inter = W * mask_f
        W_intra = W * (1.0 - mask_f)

        out_intra = torch.einsum('ncuv,nctv->nctu', W_intra, x3)

        # Disable interaction entirely (used for early layers ablation/stability)
        if not self.inter_enable:
            return out_intra

        out_inter = torch.einsum('ncuv,nctv->nctu', W_inter, x3)

        if not self.inter_gate:
            factor = self.inter_factor.view(1, 1, 1, 1)
            refined_inter = out_inter * factor
            if self.capture_attention:
                self.last_attention_capture = {
                    'x_intra': out_intra.detach().cpu(),
                    'x_inter': out_inter.detach().cpu(),
                    'gate': None,
                    'gamma': None,
                    'gate_type': 'none',
                    'x_inter_refined': refined_inter.detach().cpu(),
                }
            return out_intra + refined_inter

        if self.inter_gate_type == 'channel':
            descriptor = out_inter.mean(dim=(2, 3))
            gate = self.gate_act(self.gate_fc2(torch.relu(self.gate_fc1(descriptor))))
            gate = gate.unsqueeze(-1).unsqueeze(-1)  # (N,out,1,1)
        else:
            # Swap person halves so every target node is gated from the other
            # person's input features.
            x_for_gate = x
            if x.shape[-1] % 2 == 0:
                p = x.shape[-1] // 2
                if p > 0:
                    x_for_gate = torch.cat([x[..., p:], x[..., :p]], dim=-1)
            gate = self.gate_act(self.gate_conv(x_for_gate))  # (N,out,T,V)

        factor = self.inter_factor.view(1, 1, 1, 1)
        if self.inter_gate_type in ('joint', 'scalar_joint'):
            gamma = self.inter_gamma.view(1, -1, 1, 1)
            refined_inter = out_inter * gate * gamma * factor
        else:
            gamma = None
            refined_inter = out_inter * gate * factor
        if self.capture_attention:
            self.last_attention_capture = {
                'x_intra': out_intra.detach().cpu(),
                'x_inter': out_inter.detach().cpu(),
                'gate': gate.detach().cpu(),
                'gamma': gamma.detach().cpu() if gamma is not None else None,
                'gate_type': self.inter_gate_type,
                'x_inter_refined': refined_inter.detach().cpu(),
            }
        return out_intra + refined_inter

# ------------------- Units -------------------
class unit_tcn(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=9, stride=1):
        super().__init__()
        pad = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(in_channels, out_channels, (kernel_size, 1),
                              padding=(pad, 0), stride=(stride, 1))
        self.bn = nn.BatchNorm2d(out_channels)
        conv_init(self.conv)
        bn_init(self.bn, 1)

    def forward(self, x):
        return self.bn(self.conv(x))

class unit_gcn(nn.Module):
    def __init__(self, in_channels, out_channels, A, adaptive=True, residual=True, num_point=25, num_person=2,
                 inter_enable: bool = True, inter_gate: bool = True, inter_init: str = 'graph', inter_gamma_init: float = 0.0,
                 inter_connect: str = 'full', freeze_intra: bool = False,
                 inter_gate_type: str = 'channel', inter_reduction: int = 16):
        super().__init__()
        self.adaptive = adaptive
        self.inter_enable = inter_enable
        self.freeze_intra = freeze_intra
        self.num_subset = A.shape[0]
        self.convs = nn.ModuleList([
            CTRGC(in_channels, out_channels, inter_enable=inter_enable, inter_gate=inter_gate, inter_gamma_init=inter_gamma_init,
                  freeze_intra=self.freeze_intra, inter_gate_type=inter_gate_type,
                  inter_reduction=inter_reduction)
            for _ in range(self.num_subset)
        ])

        if residual:
            self.down = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1),
                nn.BatchNorm2d(out_channels)
            ) if in_channels != out_channels else (lambda x: x)
        else:
            self.down = lambda x: 0

        if self.adaptive:
            self.PA = nn.Parameter(torch.from_numpy(A.astype(np.float32)))  # (K,V,V)

            # inter_edge_mask: 跨人边 mask（按 2人×25点）
            V = A.shape[-1]
            self.inter_edge_mask = torch.zeros((V, V), dtype=torch.bool)
            p = num_point

            mode = str(inter_connect).lower() if inter_connect is not None else 'full'
            if mode in {'full', 'all'}:
                self.inter_edge_mask[0:p, p:2*p] = True
                self.inter_edge_mask[p:2*p, 0:p] = True
            elif mode in {'pair', 'one2one', 'same_joint'}:
                for i in range(p):
                    j = i + p
                    if j < V:
                        self.inter_edge_mask[i, j] = True
                        self.inter_edge_mask[j, i] = True
            elif mode in {'none', 'no'}:
                pass
            else:
                raise ValueError(f"Unknown inter_connect={inter_connect}")

            # Optional zero initialization for cross-person edges.
            if inter_init is not None and str(inter_init).lower() in {'zero', 'zeros', '0'}:
                with torch.no_grad():
                    self.PA.data[:, self.inter_edge_mask] = 0.0
            # Optionally freeze intra-person edges so only inter edges are learnable
            if self.freeze_intra:
                mask = torch.zeros_like(self.PA)
                mask[:, self.inter_edge_mask] = 1.0
                self._pa_grad_mask = mask
                def _pa_hook(grad):
                    return grad * self._pa_grad_mask.to(grad.device)
                self.PA.register_hook(_pa_hook)
        else:
            self.A = Variable(torch.from_numpy(A.astype(np.float32)), requires_grad=False)

        self.alpha = nn.Parameter(torch.zeros(1))
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                conv_init(m)
            elif isinstance(m, nn.BatchNorm2d):
                bn_init(m, 1)
        bn_init(self.bn, 1e-6)

    def forward(self, x):
        y = None
        A = self.PA if self.adaptive else self.A.to(x.device)
        V_in = x.shape[-1]

        # mask is defined on the graph node space (usually V=50)
        inter_mask = getattr(self, 'inter_edge_mask', None)

        for i in range(self.num_subset):
            Ai = fit_A(A[i], V_in)
            z = self.convs[i](x, Ai, self.alpha, inter_edge_mask=inter_mask)
            y = z + y if y is not None else z

        y = self.bn(y)
        y = y + self.down(x)
        y = self.relu(y)
        return y

    def set_inter_factor(self, factor: float):
        for conv in self.convs:
            if hasattr(conv, 'set_inter_factor'):
                conv.set_inter_factor(factor)

class TCN_GCN_unit(nn.Module):
    def __init__(self, in_channels, out_channels, A, stride=1, residual=True, adaptive=True,
                 kernel_size=5, dilations=[1, 2], num_point=25, num_person=2, inter_gate: bool = True,
                 inter_enable: bool = True, inter_init: str = 'graph', inter_gamma_init: float = 0.0,
                 inter_connect: str = 'full', freeze_intra: bool = False,
                 inter_gate_type: str = 'channel', inter_reduction: int = 16):
        super().__init__()
        self.gcn1 = unit_gcn(in_channels, out_channels, A, adaptive=adaptive, num_point=num_point, num_person=num_person,
                             inter_enable=inter_enable, inter_gate=inter_gate, inter_init=inter_init, inter_gamma_init=inter_gamma_init,
                             inter_connect=inter_connect, freeze_intra=freeze_intra,
                             inter_gate_type=inter_gate_type, inter_reduction=inter_reduction)
        self.tcn1 = MultiScale_TemporalConv(out_channels, out_channels, kernel_size=kernel_size, stride=stride,
                                            dilations=dilations, residual=False)
        self.relu = nn.ReLU(inplace=True)

        if not residual:
            self.residual = lambda x: 0
        elif (in_channels == out_channels) and (stride == 1):
            self.residual = lambda x: x
        else:
            self.residual = unit_tcn(in_channels, out_channels, kernel_size=1, stride=stride)

    def forward(self, x):
        return self.relu(self.tcn1(self.gcn1(x)) + self.residual(x))

    def set_inter_factor(self, factor: float):
        if hasattr(self.gcn1, 'set_inter_factor'):
            self.gcn1.set_inter_factor(factor)

# ------------------- Model -------------------
class Model(nn.Module):
    """
    双人互动 CTR-GCN（50节点图）
    输入兼容：
      - (N,T,150) 其中 150 = 3*25*2
      - (N,C,T,V,M)
    """
    def __init__(self, num_class=26, num_point=25, num_person=2, graph=None, graph_args=dict(),
                 in_channels=3, drop_out=0, adaptive=True, inter_gate: bool = True,
                 inter_init: str = 'graph', inter_gamma_init: float = 0.0, inter_start_layer: int = 1,
                 freeze_intra: bool = False, inter_gate_type: str = 'channel',
                 inter_reduction: int = 16):
        super().__init__()
        if graph is None:
            raise ValueError("graph must be provided")

        Graph = import_class(graph)
        self.graph = Graph(**graph_args)
        self.pool_present_only = inter_gate_type != 'scalar_joint'
        A = self.graph.A  # (K,50,50)
        # how inter edges are constructed in the base graph (full/pair/none)
        self.inter_connect = getattr(self.graph, 'inter_connect', graph_args.get('inter_connect', 'full'))

        self.num_class = num_class
        self.num_point = num_point                 # 配置里的 num_point；通常填每人 25，若填 50 代表两人合并
        self.num_person = num_person
        self.freeze_intra = freeze_intra
        self.in_channels = in_channels
        # 实际每人关节点数：常规填 25，若误写成 50（两人总点数），再除以 num_person；否则直接用 num_point。
        self.points_per_person = num_point // num_person if num_point > 30 else num_point

        # 这里 BN 的输入维仍按原始 (M*V*C) = 2*25*3=150 来做
        self.data_bn = nn.BatchNorm1d(num_person * in_channels * self.points_per_person)

        base_channel = 64

        def _mk(layer_idx: int, in_c: int, out_c: int, stride: int = 1, residual: bool = True):
            enable = layer_idx >= int(inter_start_layer)
            gate = bool(inter_gate) and enable
            gamma_init = float(inter_gamma_init) if enable else 0.0
            return TCN_GCN_unit(
                in_c, out_c, A, stride=stride, residual=residual, adaptive=adaptive,
                num_point=num_point, num_person=num_person,
                inter_enable=enable, inter_gate=gate, inter_init=inter_init, inter_gamma_init=gamma_init,
                inter_connect=self.inter_connect,
                freeze_intra=self.freeze_intra,
                inter_gate_type=inter_gate_type,
                inter_reduction=inter_reduction,
            )

        self.l1 = _mk(1, in_channels, base_channel, residual=False)
        self.l2 = _mk(2, base_channel, base_channel)
        self.l3 = _mk(3, base_channel, base_channel)
        self.l4 = _mk(4, base_channel, base_channel)
        self.l5 = _mk(5, base_channel, base_channel * 2, stride=2)
        self.l6 = _mk(6, base_channel * 2, base_channel * 2)
        self.l7 = _mk(7, base_channel * 2, base_channel * 2)
        self.l8 = _mk(8, base_channel * 2, base_channel * 4, stride=2)
        self.l9 = _mk(9, base_channel * 4, base_channel * 4)
        self.l10 = _mk(10, base_channel * 4, base_channel * 4)

        self.fc = nn.Linear(base_channel * 4, num_class)
        nn.init.normal_(self.fc.weight, 0, math.sqrt(2. / num_class))
        bn_init(self.data_bn, 1)

        self.drop_out = nn.Dropout(drop_out) if drop_out else (lambda x: x)

    def forward(self, x):
        # 统一先变成 (N,C,T,V=25,M=2) 做 BN，再拼成 (N,C,T,V=50,M=1)
        p = self.points_per_person
        if len(x.shape) == 3:
            # (N,T,VC) 其中 VC = C*V*M = in_channels * 25 * 2
            N, T, VC = x.shape
            expected = self.in_channels * p * self.num_person
            if VC != expected:
                raise ValueError(f"Expected VC={expected} but got {VC}. Please set model_args.in_channels correctly.")
            x = x.view(N, T, self.num_person, p, self.in_channels)
            x = x.permute(0, 4, 1, 3, 2).contiguous()  # (N,C,T,25,2)

        elif len(x.shape) == 5:
            N, C, T, V, M = x.shape
            if V == p * self.num_person and M == 1:
                # (N,C,T,50,1) -> (N,C,T,25,2)
                x_ = x.squeeze(-1)
                x1 = x_[..., :p]
                x2 = x_[..., p:]
                x = torch.stack([x1, x2], dim=-1).contiguous()
                V, M = p, self.num_person
            elif V == p and M == self.num_person:
                pass
            else:
                raise ValueError(
                    f"Unsupported (V,M)=({V},{M}) for interaction graph; expected ({p},{self.num_person}) or ({p*self.num_person},1)"
                )
        else:
            raise ValueError(f"Unsupported input shape {x.shape}")

        # Batch normalization across person, joint and coordinate channels.
        N, C, T, V, M = x.size()
        if C != self.in_channels:
            raise ValueError(f"Input C={C} but model in_channels={self.in_channels}. Please set model_args.in_channels.")

        # Track which persons are actually present (some samples have only one valid person).
        # shape: (N,M)
        with torch.no_grad():
            person_present = (x.abs().sum(dim=(1, 2, 3)) > 0)  # (N,M)

        x = x.permute(0, 4, 3, 1, 2).contiguous().view(N, M * V * C, T)
        x = self.data_bn(x)
        x = x.view(N, M, V, C, T).permute(0, 3, 4, 2, 1).contiguous()  # (N,C,T,25,2)

        # 拼成 50 节点 (N,C,T,50,1)
        x1 = x[..., 0]
        x2 = x[..., 1]
        x = torch.cat([x1, x2], dim=3).unsqueeze(-1)

        # backbone：按 CTR-GCN 的 N*M 展开（此处 M=1）
        N, C, T, V, M = x.size()
        x = x.permute(0, 4, 1, 2, 3).contiguous().view(N * M, C, T, V)

        x = self.l1(x); x = self.l2(x); x = self.l3(x); x = self.l4(x)
        x = self.l5(x); x = self.l6(x); x = self.l7(x)
        x = self.l8(x); x = self.l9(x); x = self.l10(x)

        c_new = x.size(1)
        T2 = x.size(2)
        V2 = x.size(3)

        # Average features over the people present in the sequence.
        if self.pool_present_only and V2 == 2 * p:
            x = x.view(N, c_new, T2, 2, p).permute(0, 3, 1, 2, 4).contiguous()  # (N,2,C,T,V)
            feat = x.mean(dim=(3, 4))  # (N,2,C)

            w = person_present.to(dtype=feat.dtype, device=feat.device)  # (N,2)
            denom = w.sum(dim=1, keepdim=True).clamp(min=1.0)  # (N,1)
            x = (feat * w.unsqueeze(-1)).sum(dim=1) / denom  # (N,C)
        else:
            # Fallback: original global average
            x = x.view(N, M, c_new, -1).mean(3).mean(1)

        x = self.drop_out(x)
        return self.fc(x)

    def set_inter_factor(self, factor: float):
        for layer_name in ['l1','l2','l3','l4','l5','l6','l7','l8','l9','l10']:
            layer = getattr(self, layer_name, None)
            if layer is not None and hasattr(layer, 'set_inter_factor'):
                layer.set_inter_factor(factor)

    def set_attention_capture(self, enabled: bool = True, layer_name: str = 'l10'):
        """Capture inter-person tensors from one spatial interaction block.

        """
        if not hasattr(self, layer_name):
            raise ValueError(f'Unknown interaction layer: {layer_name}')

        for name in ['l1','l2','l3','l4','l5','l6','l7','l8','l9','l10']:
            layer = getattr(self, name, None)
            convs = getattr(getattr(layer, 'gcn1', None), 'convs', [])
            for conv in convs:
                if hasattr(conv, 'set_attention_capture'):
                    conv.set_attention_capture(bool(enabled) and name == layer_name)

    def get_attention_capture(self, layer_name: str = 'l10'):
        """Return captures for every spatial partition in ``layer_name``."""
        if not hasattr(self, layer_name):
            raise ValueError(f'Unknown interaction layer: {layer_name}')
        layer = getattr(self, layer_name)
        convs = getattr(getattr(layer, 'gcn1', None), 'convs', [])
        captures = [getattr(conv, 'last_attention_capture', None) for conv in convs]
        captures = [item for item in captures if item is not None]
        if not captures:
            raise RuntimeError(
                'No attention tensors were captured. Enable capture before the '
                'forward pass and select a layer whose inter-person gate is active.'
            )
        return captures
