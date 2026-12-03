"""
snn_lib — shared ANN->SNN conversion machinery for the threshold-balancing study.
(v4 — adds single-pass multi-T evaluation and finite-T sequential LSQ calibration
with closed-form refinement, preserving exact v3 simulator semantics.)

Conventions (identical for ALL scaling rules, so comparisons stay fair):
- Every spiking site (one per ReLU in the source ANN) is an IF neuron, threshold = 1.
- Per-layer scale lambda is folded into the weights AND the bias, differently:
    weights: scale by lam[l-1] / lam[l]      (spikes arrive in lam[l-1] rate units)
    bias:     scale by 1 / lam[l]            (the bias never passes through the
                                             previous layer's rate decoding!)
  with lam[-1] := 1 for the raw input.
- Identity shortcuts (ResNet blocks without a 1x1 conv) contribute
    s * (lam[l-1] / lam[l])  to the membrane current.
- Membrane update per timestep: initialized at v = 0.5 (theta/2), linear integration
  v = v + input (no zero clamp); fire if v >= 1 (at most ONE spike per timestep);
  soft reset: v -= 1.
- Decoded activation of site l  ~=  lam[l] * (spike count / T).   [rate decoding]
- Final linear layer stays analogue: argmax over fc(decoded rates).
- MaxPool on spike trains = exact cumulative max-pooling (cur_pool - prev_pool).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ══════════════════════════════════════════════════════════════════════════════
# 1. ANN definitions (identical parameters to Notebook 1's models)
# ══════════════════════════════════════════════════════════════════════════════

class VGGSmall(nn.Module):
    """Compact VGG-style CNN for CIFAR-10 / CIFAR-100 (~2.7M params)."""
    def __init__(self, num_classes=10):
        super().__init__()
        cfg = [64, 64, 'M', 128, 128, 'M', 256, 256, 'M', 512, 512, 'M']
        layers, in_ch = [], 3
        for v in cfg:
            if v == 'M':
                layers.append(nn.MaxPool2d(2))
            else:
                layers += [nn.Conv2d(in_ch, v, 3, padding=1, bias=False),
                           nn.BatchNorm2d(v),
                           nn.ReLU(inplace=True)]
                in_ch = v
        self.features = nn.Sequential(*layers)   # 32x32 -> 2x2
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 2 * 2, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class BasicBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_ch)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch))
        self.relu1 = nn.ReLU()
        self.relu2 = nn.ReLU()

    def forward(self, x):
        out = self.relu1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu2(out + self.shortcut(x))


class ResNet20(nn.Module):
    """Standard ResNet-20 for CIFAR-10 / CIFAR-100 (~0.27M params)."""
    def __init__(self, num_classes=10, n=3):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(16)
        self.relu0 = nn.ReLU()
        self.layer1 = self._make_layer(16, 16, n, stride=1)
        self.layer2 = self._make_layer(16, 32, n, stride=2)
        self.layer3 = self._make_layer(32, 64, n, stride=2)
        self.fc = nn.Linear(64, num_classes)

    def _make_layer(self, in_ch, out_ch, n, stride):
        return nn.Sequential(
            BasicBlock(in_ch, out_ch, stride),
            *[BasicBlock(out_ch, out_ch) for _ in range(n - 1)])

    def forward(self, x):
        out = self.relu0(self.bn1(self.conv1(x)))
        out = self.layer3(self.layer2(self.layer1(out)))
        out = F.adaptive_avg_pool2d(out, 1).flatten(1)
        return self.fc(out)


# ══════════════════════════════════════════════════════════════════════════════
# 2. ANN side: ReLU sites + activation recording
# ══════════════════════════════════════════════════════════════════════════════

def get_relu_modules(model):
    """ReLU modules in definition order (== execution order for both models).
    VGG-small -> 9 sites (8 convs + fc1); ResNet-20 -> 19 sites (stem + 9 blocks x 2)."""
    return [m for m in model.modules() if isinstance(m, nn.ReLU)]


def get_ann_site_activations(model, x, relu_mods):
    """Run the ANN once; return the ReLU output at every site (the fit targets)."""
    acts = [None] * len(relu_mods)
    handles = []
    def _mk(i):
        def _hook(mod, inp, out):
            acts[i] = out.detach()
        return _hook
    for i, m in enumerate(relu_mods):
        handles.append(m.register_forward_hook(_mk(i)))
    with torch.no_grad():
        model(x)
    for h in handles:
        h.remove()
    return acts


# ══════════════════════════════════════════════════════════════════════════════
# 3. Folding: absorb BatchNorm into conv weights (eval-mode running statistics)
# ══════════════════════════════════════════════════════════════════════════════

def fold_bn(conv, bn):
    """Return (w, b) with BatchNorm folded into the conv (eval-mode behaviour)."""
    if bn is None:
        w = conv.weight.detach()
        b = conv.bias.detach() if conv.bias is not None \
            else torch.zeros(w.shape[0], device=w.device)
        return w, b
    scale = bn.weight.detach() / torch.sqrt(bn.running_var + bn.eps)
    w = conv.weight.detach() * scale.view(-1, 1, 1, 1)
    b = bn.bias.detach() - bn.running_mean * scale
    if conv.bias is not None:
        b = b + conv.bias.detach() * scale
    return w, b


def vgg_sites(ann):
    """Extract VGG's folded conv sites (with maxpool flags) + fc1/fc2."""
    sites = []
    cur_conv, cur_bn = None, None
    for m in ann.features:
        if isinstance(m, nn.Conv2d):
            cur_conv, cur_bn = m, None
        elif isinstance(m, nn.BatchNorm2d):
            cur_bn = m
        elif isinstance(m, nn.ReLU):
            w, b = fold_bn(cur_conv, cur_bn)
            sites.append({'w': w, 'b': b,
                          'stride': cur_conv.stride,
                          'padding': cur_conv.padding,
                          'pool': False})
        elif isinstance(m, nn.MaxPool2d):
            sites[-1]['pool'] = True
    fc1, fc2 = ann.classifier[1], ann.classifier[4]
    return sites, fc1, fc2


# ══════════════════════════════════════════════════════════════════════════════
# 4. SNN side: converted models (theta = 1, soft reset, no membrane clamp)
# ══════════════════════════════════════════════════════════════════════════════

class VGGSNN:
    """VGG-small converted: 9 spiking sites (8 convs + fc1), fc2 analogue."""
    n_sites = 9

    def __init__(self, ann, lambdas):
        assert len(lambdas) == self.n_sites
        lam = [float(v) for v in lambdas]
        self.lambdas = lam
        sites, fc1, fc2 = vgg_sites(ann)
        prev = 1.0                                   # lambda_0 = 1 (raw input)
        self.ops = []
        for i in range(8):
            fw = prev / lam[i]                        # weight scale lam[l-1]/lam[l]
            fb = 1.0 / lam[i]                         # bias scale 1/lam[l]
            s = sites[i]
            self.ops.append({'w': s['w'] * fw, 'b': s['b'] * fb,
                             'stride': s['stride'], 'padding': s['padding'],
                             'pool': s['pool']})
            prev = lam[i]
        fw = prev / lam[8]                            # fc1 site: weight scale
        fb = 1.0 / lam[8]                             # bias scale
        self.fc1w = fc1.weight.detach() * fw
        self.fc1b = fc1.bias.detach() * fb
        self.fc2w = fc2.weight.detach() * lam[8]      # analogue fc2
        self.fc2b = fc2.bias.detach()

    def forward(self, x, T, stop_after=None, warmup=0):
        """Run T timesteps. Returns (logits, counts). With stop_after=i, only
        runs up to site i across all T timesteps and returns (None, counts)."""
        v = [None] * self.n_sites
        counts = [None] * self.n_sites
        prev_pool = [None] * self.n_sites
        meas_counts = None
        o0 = F.conv2d(x, self.ops[0]['w'], self.ops[0]['b'],
                      stride=self.ops[0]['stride'], padding=self.ops[0]['padding'])
        for t in range(T):
            s = None
            for i in range(self.n_sites):
                if i == 0:
                    o = o0
                elif i < 8:
                    o = F.conv2d(s, self.ops[i]['w'], self.ops[i]['b'],
                                 stride=self.ops[i]['stride'],
                                 padding=self.ops[i]['padding'])
                else:
                    o = F.linear(s.flatten(1), self.fc1w, self.fc1b)
                if v[i] is None:
                    v[i] = torch.full_like(o, 0.5)   # half-threshold init (theta/2)
                v[i] = v[i] + o                      # linear integration (no zero clamp)
                sp = (v[i] >= 1.0).float()           # fire (one spike max)
                v[i] = v[i] - sp                     # soft reset
                counts[i] = sp if counts[i] is None else counts[i] + sp
                s = sp
                if i < 8 and self.ops[i]['pool']:
                    cur_pool = F.max_pool2d(counts[i], 2)
                    s = cur_pool if prev_pool[i] is None else cur_pool - prev_pool[i]
                    prev_pool[i] = cur_pool
                if stop_after == i:
                    if warmup > 0 and t >= warmup:
                        meas_counts = sp if meas_counts is None else meas_counts + sp
                    break
        if stop_after is not None:
            if warmup > 0:
                counts[stop_after] = meas_counts if meas_counts is not None else torch.zeros_like(counts[stop_after])
            return None, counts
        rate = counts[8] / T                         # decoded fc1 firing rate
        logits = F.linear(rate, self.fc2w, self.fc2b)
        return logits, counts

    def forward_multi_T(self, x, T_list):
        """Run one pass of max(T_list) timesteps and snapshot (logits, spike_sum)
        at every T in T_list. Bit-identical to calling forward(x, T) separately."""
        T_set = set(int(t) for t in T_list)
        T_max = max(T_set)
        v = [None] * self.n_sites
        counts = [None] * self.n_sites
        prev_pool = [None] * self.n_sites
        out = {}
        o0 = F.conv2d(x, self.ops[0]['w'], self.ops[0]['b'],
                      stride=self.ops[0]['stride'], padding=self.ops[0]['padding'])
        for t in range(T_max):
            s = None
            for i in range(self.n_sites):
                if i == 0:
                    o = o0
                elif i < 8:
                    o = F.conv2d(s, self.ops[i]['w'], self.ops[i]['b'],
                                 stride=self.ops[i]['stride'],
                                 padding=self.ops[i]['padding'])
                else:
                    o = F.linear(s.flatten(1), self.fc1w, self.fc1b)
                if v[i] is None:
                    v[i] = torch.full_like(o, 0.5)
                v[i] = v[i] + o
                sp = (v[i] >= 1.0).float()
                v[i] = v[i] - sp
                counts[i] = sp if counts[i] is None else counts[i] + sp
                s = sp
                if i < 8 and self.ops[i]['pool']:
                    cur_pool = F.max_pool2d(counts[i], 2)
                    s = cur_pool if prev_pool[i] is None else cur_pool - prev_pool[i]
                    prev_pool[i] = cur_pool
            cur_T = t + 1
            if cur_T in T_set:
                rate = counts[8] / float(cur_T)
                logits = F.linear(rate, self.fc2w, self.fc2b)
                spk_sum = sum(c.sum().item() for c in counts if c is not None)
                out[cur_T] = (logits, spk_sum)
        return out

    def forward_site_candidates(self, x, T, site_idx, cand_lams):
        """Run sites 0..site_idx-1 with self.lambdas and evaluate all candidate
        scales `cand_lams` at `site_idx` simultaneously in a single pass.
        Returns spike counts at `site_idx` with shape (K, B, ...)."""
        K = len(cand_lams)
        cur_lam = self.lambdas[site_idx]
        v = [None] * site_idx
        counts = [None] * site_idx
        prev_pool = [None] * site_idx
        vc = None
        cntc = None
        scale_t = None
        o0 = F.conv2d(x, self.ops[0]['w'], self.ops[0]['b'],
                      stride=self.ops[0]['stride'], padding=self.ops[0]['padding'])
        for t in range(T):
            s = None
            for i in range(site_idx + 1):
                if i == 0:
                    o = o0
                elif i < 8:
                    o = F.conv2d(s, self.ops[i]['w'], self.ops[i]['b'],
                                 stride=self.ops[i]['stride'],
                                 padding=self.ops[i]['padding'])
                else:
                    o = F.linear(s.flatten(1), self.fc1w, self.fc1b)
                if i == site_idx:
                    if vc is None:
                        lams_t = torch.tensor(cand_lams, dtype=o.dtype, device=o.device)
                        lams_t = lams_t.view((K,) + (1,) * o.ndim)
                        scale_t = cur_lam / lams_t
                        vc = torch.full((K,) + o.shape, 0.5, dtype=o.dtype, device=o.device)
                        cntc = torch.zeros_like(vc)
                    vc = vc + o.unsqueeze(0) * scale_t
                    spc = (vc >= 1.0).float()
                    vc = vc - spc
                    cntc = cntc + spc
                    break
                if v[i] is None:
                    v[i] = torch.full_like(o, 0.5)
                v[i] = v[i] + o
                sp = (v[i] >= 1.0).float()
                v[i] = v[i] - sp
                counts[i] = sp if counts[i] is None else counts[i] + sp
                s = sp
                if i < 8 and self.ops[i]['pool']:
                    cur_pool = F.max_pool2d(counts[i], 2)
                    s = cur_pool if prev_pool[i] is None else cur_pool - prev_pool[i]
                    prev_pool[i] = cur_pool
        return cntc


class ResNetSNN:
    """ResNet-20 converted: 19 spiking sites; residual add = currents summed
    at the membrane BEFORE firing; fc analogue."""
    n_sites = 19

    def __init__(self, ann, lambdas):
        assert len(lambdas) == self.n_sites
        lam = [float(v) for v in lambdas]
        self.lambdas = lam
        w0, b0 = fold_bn(ann.conv1, ann.bn1)          # stem, site 0
        f0w, f0b = 1.0 / lam[0], 1.0 / lam[0]
        self.w0, self.b0 = w0 * f0w, b0 * f0b
        blocks = list(ann.layer1) + list(ann.layer2) + list(ann.layer3)
        self.blocks = []
        for k, blk in enumerate(blocks):
            i1, i2 = 2 * k + 1, 2 * k + 2
            prev = lam[0] if k == 0 else lam[2 * k]   # lambda of block input
            w1, b1 = fold_bn(blk.conv1, blk.bn1)
            f1w, f1b = prev / lam[i1], 1.0 / lam[i1]
            w2, b2 = fold_bn(blk.conv2, blk.bn2)
            f2w, f2b = lam[i1] / lam[i2], 1.0 / lam[i2]
            short = None
            if len(blk.shortcut) > 0:
                ws, bs = fold_bn(blk.shortcut[0], blk.shortcut[1])
                short = {'w': ws * (prev / lam[i2]),           # 1x1 conv shortcut
                         'b': bs * (1.0 / lam[i2]),
                         'stride': blk.shortcut[0].stride}
            self.blocks.append({'w1': w1 * f1w, 'b1': b1 * f1b, 'stride1': blk.conv1.stride,
                                'w2': w2 * f2w, 'b2': b2 * f2b, 'stride2': blk.conv2.stride,
                                'short': short,
                                'ident_scale': prev / lam[i2]})
        self.fcw = ann.fc.weight.detach() * lam[18]   # analogue fc
        self.fcb = ann.fc.bias.detach()

    def forward(self, x, T, stop_after=None, warmup=0):
        v = [None] * self.n_sites
        counts = [None] * self.n_sites
        pooled_sum = None
        meas_counts = None
        o0 = F.conv2d(x, self.w0, self.b0, padding=1)
        v[0] = torch.full_like(o0, 0.5)              # half-threshold init (theta/2)
        for t in range(T):
            # stem (site 0)
            v[0] = v[0] + o0
            sp = (v[0] >= 1.0).float(); v[0] = v[0] - sp
            counts[0] = sp if counts[0] is None else counts[0] + sp
            s = sp
            if stop_after == 0:
                if warmup > 0 and t >= warmup:
                    meas_counts = sp if meas_counts is None else meas_counts + sp
                continue
            # 9 residual blocks (sites 1..18)
            for k, blk in enumerate(self.blocks):
                i1, i2 = 2 * k + 1, 2 * k + 2
                o1 = F.conv2d(s, blk['w1'], blk['b1'],
                              stride=blk['stride1'], padding=1)
                if v[i1] is None:
                    v[i1] = torch.full_like(o1, 0.5)
                v[i1] = v[i1] + o1
                sp1 = (v[i1] >= 1.0).float(); v[i1] = v[i1] - sp1
                counts[i1] = sp1 if counts[i1] is None else counts[i1] + sp1
                if stop_after == i1:
                    if warmup > 0 and t >= warmup:
                        meas_counts = sp1 if meas_counts is None else meas_counts + sp1
                    break
                o2 = F.conv2d(sp1, blk['w2'], blk['b2'],
                              stride=blk['stride2'], padding=1)
                if blk['short'] is not None:       # 1x1 conv shortcut
                    o2 = o2 + F.conv2d(s, blk['short']['w'], blk['short']['b'],
                                       stride=blk['short']['stride'])
                else:                              # identity shortcut
                    o2 = o2 + s * blk['ident_scale']
                if v[i2] is None:
                    v[i2] = torch.full_like(o2, 0.5)
                v[i2] = v[i2] + o2
                sp2 = (v[i2] >= 1.0).float(); v[i2] = v[i2] - sp2
                counts[i2] = sp2 if counts[i2] is None else counts[i2] + sp2
                s = sp2
                if stop_after == i2:
                    if warmup > 0 and t >= warmup:
                        meas_counts = sp2 if meas_counts is None else meas_counts + sp2
                    break
            if stop_after is not None:
                continue
            p = F.adaptive_avg_pool2d(s, 1).flatten(1)
            pooled_sum = p if pooled_sum is None else pooled_sum + p
        if stop_after is not None:
            if warmup > 0:
                counts[stop_after] = meas_counts if meas_counts is not None else torch.zeros_like(counts[stop_after])
            return None, counts
        rate = pooled_sum / T
        logits = F.linear(rate, self.fcw, self.fcb)
        return logits, counts

    def forward_multi_T(self, x, T_list):
        """Run one pass of max(T_list) timesteps and snapshot (logits, spike_sum)
        at every T in T_list. Bit-identical to calling forward(x, T) separately."""
        T_set = set(int(t) for t in T_list)
        T_max = max(T_set)
        v = [None] * self.n_sites
        counts = [None] * self.n_sites
        pooled_sum = None
        out = {}
        o0 = F.conv2d(x, self.w0, self.b0, padding=1)
        v[0] = torch.full_like(o0, 0.5)
        for t in range(T_max):
            v[0] = v[0] + o0
            sp = (v[0] >= 1.0).float(); v[0] = v[0] - sp
            counts[0] = sp if counts[0] is None else counts[0] + sp
            s = sp
            for k, blk in enumerate(self.blocks):
                i1, i2 = 2 * k + 1, 2 * k + 2
                o1 = F.conv2d(s, blk['w1'], blk['b1'],
                              stride=blk['stride1'], padding=1)
                if v[i1] is None:
                    v[i1] = torch.full_like(o1, 0.5)
                v[i1] = v[i1] + o1
                sp1 = (v[i1] >= 1.0).float(); v[i1] = v[i1] - sp1
                counts[i1] = sp1 if counts[i1] is None else counts[i1] + sp1
                o2 = F.conv2d(sp1, blk['w2'], blk['b2'],
                              stride=blk['stride2'], padding=1)
                if blk['short'] is not None:
                    o2 = o2 + F.conv2d(s, blk['short']['w'], blk['short']['b'],
                                       stride=blk['short']['stride'])
                else:
                    o2 = o2 + s * blk['ident_scale']
                if v[i2] is None:
                    v[i2] = torch.full_like(o2, 0.5)
                v[i2] = v[i2] + o2
                sp2 = (v[i2] >= 1.0).float(); v[i2] = v[i2] - sp2
                counts[i2] = sp2 if counts[i2] is None else counts[i2] + sp2
                s = sp2
            p = F.adaptive_avg_pool2d(s, 1).flatten(1)
            pooled_sum = p if pooled_sum is None else pooled_sum + p
            cur_T = t + 1
            if cur_T in T_set:
                rate = pooled_sum / float(cur_T)
                logits = F.linear(rate, self.fcw, self.fcb)
                spk_sum = sum(c.sum().item() for c in counts if c is not None)
                out[cur_T] = (logits, spk_sum)
        return out

    def forward_site_candidates(self, x, T, site_idx, cand_lams):
        """Run sites 0..site_idx-1 with self.lambdas and evaluate all candidate
        scales `cand_lams` at `site_idx` simultaneously in a single pass.
        Returns spike counts at `site_idx` with shape (K, B, ...)."""
        K = len(cand_lams)
        cur_lam = self.lambdas[site_idx]
        v = [None] * site_idx
        vc = None
        cntc = None
        scale_t = None
        o0 = F.conv2d(x, self.w0, self.b0, padding=1)
        if site_idx > 0:
            v[0] = torch.full_like(o0, 0.5)
        for t in range(T):
            if site_idx == 0:
                if vc is None:
                    lams_t = torch.tensor(cand_lams, dtype=o0.dtype, device=o0.device).view(K, 1, 1, 1, 1)
                    scale_t = cur_lam / lams_t
                    vc = torch.full((K,) + o0.shape, 0.5, dtype=o0.dtype, device=o0.device)
                    cntc = torch.zeros_like(vc)
                vc = vc + o0.unsqueeze(0) * scale_t
                spc = (vc >= 1.0).float()
                vc = vc - spc
                cntc = cntc + spc
                continue
            v[0] = v[0] + o0
            sp = (v[0] >= 1.0).float(); v[0] = v[0] - sp
            s = sp
            for k, blk in enumerate(self.blocks):
                i1, i2 = 2 * k + 1, 2 * k + 2
                o1 = F.conv2d(s, blk['w1'], blk['b1'],
                              stride=blk['stride1'], padding=1)
                if site_idx == i1:
                    if vc is None:
                        lams_t = torch.tensor(cand_lams, dtype=o1.dtype, device=o1.device).view(K, 1, 1, 1, 1)
                        scale_t = cur_lam / lams_t
                        vc = torch.full((K,) + o1.shape, 0.5, dtype=o1.dtype, device=o1.device)
                        cntc = torch.zeros_like(vc)
                    vc = vc + o1.unsqueeze(0) * scale_t
                    spc = (vc >= 1.0).float(); vc = vc - spc; cntc = cntc + spc
                    break
                if v[i1] is None:
                    v[i1] = torch.full_like(o1, 0.5)
                v[i1] = v[i1] + o1
                sp1 = (v[i1] >= 1.0).float(); v[i1] = v[i1] - sp1
                o2 = F.conv2d(sp1, blk['w2'], blk['b2'],
                              stride=blk['stride2'], padding=1)
                if blk['short'] is not None:
                    o2 = o2 + F.conv2d(s, blk['short']['w'], blk['short']['b'],
                                       stride=blk['short']['stride'])
                else:
                    o2 = o2 + s * blk['ident_scale']
                if site_idx == i2:
                    if vc is None:
                        lams_t = torch.tensor(cand_lams, dtype=o2.dtype, device=o2.device).view(K, 1, 1, 1, 1)
                        scale_t = cur_lam / lams_t
                        vc = torch.full((K,) + o2.shape, 0.5, dtype=o2.dtype, device=o2.device)
                        cntc = torch.zeros_like(vc)
                    vc = vc + o2.unsqueeze(0) * scale_t
                    spc = (vc >= 1.0).float(); vc = vc - spc; cntc = cntc + spc
                    break
                if v[i2] is None:
                    v[i2] = torch.full_like(o2, 0.5)
                v[i2] = v[i2] + o2
                sp2 = (v[i2] >= 1.0).float(); v[i2] = v[i2] - sp2
                s = sp2
        return cntc


# ══════════════════════════════════════════════════════════════════════════════
# 5. Evaluation helpers
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_ann(model, batches, device='cuda'):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for xb, yb in batches:
            pred = model(xb.to(device)).argmax(1).cpu()
            correct += (pred == yb).sum().item()
            total += yb.numel()
    return 100.0 * correct / total


@torch.no_grad()
def evaluate_snn(snn, batches, T, device='cuda'):
    """Returns (accuracy %, mean spikes per image)."""
    correct, total, spikes, n_img = 0, 0, 0.0, 0
    for xb, yb in batches:
        logits, counts = snn.forward(xb.to(device), T)
        pred = logits.argmax(1).cpu()
        correct += (pred == yb).sum().item()
        total += yb.numel()
        spikes += sum(c.sum().item() for c in counts if c is not None)
        n_img += yb.numel()
    return 100.0 * correct / total, spikes / n_img


@torch.no_grad()
def evaluate_snn_multi_T(snn, batches, T_list, device='cuda'):
    """Single-pass evaluation for all T in T_list.
    Returns dict {T: (accuracy %, mean spikes per image)}."""
    Ts = sorted(set(int(t) for t in T_list))
    correct = {T: 0 for T in Ts}
    spikes = {T: 0.0 for T in Ts}
    total = 0
    for xb, yb in batches:
        out = snn.forward_multi_T(xb.to(device), Ts)
        total += yb.numel()
        for T in Ts:
            logits, spk_sum = out[T]
            pred = logits.argmax(1).cpu()
            correct[T] += (pred == yb).sum().item()
            spikes[T] += spk_sum
    return {T: (100.0 * correct[T] / total, spikes[T] / total) for T in Ts}


@torch.no_grad()
def diagnose_snn_rates(ann, snn, xb, lambdas, T=64, device='cuda', verbose=True):
    """Per-site rate-vs-activation check on one batch: reports corr(a/lam, r),
    regression slope of r on a/lam, and mean target vs measured rate."""
    xb_dev = xb.to(device)
    relu_mods = get_relu_modules(ann)
    acts = get_ann_site_activations(ann, xb_dev, relu_mods)
    _, counts = snn.forward(xb_dev, T)
    rows = []
    for i in range(len(acts)):
        a = (acts[i] / float(lambdas[i])).detach().cpu().numpy().ravel()
        r = (counts[i] / float(T)).detach().cpu().numpy().ravel()
        corr = float(np.corrcoef(a, r)[0, 1]) if a.std() > 0 and r.std() > 0 else 0.0
        slope = float(np.dot(a, r) / (np.dot(a, a) + 1e-12))
        row = {'site': i, 'corr': corr, 'slope': slope,
               'mean_target': float(a.mean()), 'mean_rate': float(r.mean())}
        rows.append(row)
        if verbose:
            print(f'  site {i:2d}: corr={corr:+.4f} slope={slope:.4f} '
                  f'target={row["mean_target"]:.4f} rate={row["mean_rate"]:.4f}')
    return rows


# ══════════════════════════════════════════════════════════════════════════════
# 6. The three scaling rules
# ══════════════════════════════════════════════════════════════════════════════

def compute_rule_lambdas(ann, chunks, q=0.999, device='cuda'):
    """Baseline rules from ANN activations over the calibration chunks:
    lam_max  = largest activation per site (max-norm)
    lam_p    = q-quantile of *positive* activations per site (99.9% RobustNorm)
    """
    relu_mods = get_relu_modules(ann)
    n = len(relu_mods)
    lam_max = [0.0] * n
    pos_lists = [[] for _ in range(n)]
    for xb in chunks:
        acts = get_ann_site_activations(ann, xb.to(device), relu_mods)
        for i in range(n):
            a = acts[i].flatten()
            lam_max[i] = max(lam_max[i], a.max().item())
            pos_lists[i].append(a[a > 0].cpu())
    lam_p = []
    for i in range(n):
        pos = torch.cat(pos_lists[i]) if pos_lists[i] else torch.tensor([1.0])
        if pos.numel() == 0:
            pos = torch.tensor([1.0])
        if pos.numel() > 8_000_000:                    # subsample for quantile
            pos = pos[:: pos.numel() // 8_000_000 + 1]
        lam_p.append(torch.quantile(pos, q).item())
    return lam_max, lam_p


@torch.no_grad()
def calibrate_sequential(ann, snn_cls, chunks, lam_init, T_calib=16, iters=1,
                         device='cuda', verbose=True, sub_batch=125, ratios=None):
    """Sequential finite-T least-squares threshold calibration.

    Propagates sequentially across sites i = 0 .. n-1 against the already-calibrated
    preceding layers (< i). At site i, evaluates candidate scales centered on
    lam_init[i] (p999) and minimizes the decoded-activation least-squares error:
        min_{lam_i} sum_{j in calib} (lam_i * r_i^(j)(lam_i, T_calib) - a_i^(j))^2
    followed by a closed-form least-squares refinement check:
        lam_cf = sum(a_i * r_i) / sum(r_i^2),
    keeping lam_cf if it achieves strictly lower MSE on the calibration set.
    """
    if ratios is None:
        ratios = [0.45, 0.52, 0.60, 0.68, 0.75, 0.82, 0.88, 0.94, 1.00, 1.06, 1.14, 1.25]
    lam_anchor = [float(v) for v in lam_init]
    lam = list(lam_anchor)
    relu_mods = get_relu_modules(ann)
    n = snn_cls.n_sites
    assert len(relu_mods) == n, f'{len(relu_mods)} ReLU sites vs {n} expected'

    # Split calibration chunks into VRAM-friendly sub-batches & cache ANN targets once
    sub_xs = []
    for xb in chunks:
        for s in range(0, len(xb), sub_batch):
            sub_xs.append(xb[s:s + sub_batch])
    ann_acts_cpu = []
    for sb in sub_xs:
        acts = get_ann_site_activations(ann, sb.to(device), relu_mods)
        ann_acts_cpu.append([a.cpu() for a in acts])

    inv_T = 1.0 / float(T_calib)
    for it in range(1, iters + 1):
        for i in range(n):
            cands = [lam_anchor[i] * r for r in ratios]
            K = len(cands)
            snn = snn_cls(ann, lam)
            sse = torch.zeros(K, dtype=torch.float64)
            lams_dev = None
            for sb_idx, sb in enumerate(sub_xs):
                sb_dev = sb.to(device)
                cntc = snn.forward_site_candidates(sb_dev, T_calib, i, cands)
                target = ann_acts_cpu[sb_idx][i].to(device)
                if lams_dev is None:
                    lams_dev = torch.tensor(cands, dtype=target.dtype, device=device)
                    lams_dev = lams_t_view = lams_dev.view((K,) + (1,) * target.ndim)
                decoded = (cntc * inv_T) * lams_dev
                err = (decoded - target.unsqueeze(0)) ** 2
                sse += err.sum(dim=tuple(range(1, err.ndim))).double().cpu()
            best_idx = int(sse.argmin().item())
            best_lam = cands[best_idx]

            # Closed-form LSQ refinement check at winning spike pattern
            lam[i] = best_lam
            snn_best = snn_cls(ann, lam)
            num, den = 0.0, 0.0
            for sb_idx, sb in enumerate(sub_xs):
                cnt = snn_best.forward_site_candidates(sb.to(device), T_calib, i, [best_lam])[0]
                r = cnt * inv_T
                a = ann_acts_cpu[sb_idx][i].to(device)
                num += (a * r).sum().double().item()
                den += (r * r).sum().double().item()
            if den > 1e-10 and num > 1e-10:
                lam_cf = min(max(num / den, 0.40 * lam_anchor[i]), 1.30 * lam_anchor[i])
                if abs(lam_cf - best_lam) / best_lam > 1e-3:
                    sse_pair = torch.zeros(2, dtype=torch.float64)
                    pair = [best_lam, lam_cf]
                    for sb_idx, sb in enumerate(sub_xs):
                        cnt2 = snn_best.forward_site_candidates(sb.to(device), T_calib, i, pair)
                        target = ann_acts_cpu[sb_idx][i].to(device)
                        ld = torch.tensor(pair, dtype=target.dtype, device=device).view((2,) + (1,) * target.ndim)
                        err2 = ((cnt2 * inv_T) * ld - target.unsqueeze(0)) ** 2
                        sse_pair += err2.sum(dim=tuple(range(1, err2.ndim))).double().cpu()
                    if sse_pair[1] < sse_pair[0]:
                        best_lam = lam_cf
            lam[i] = best_lam
        if verbose:
            print(f'  pass {it}: ' + ' '.join(f'{v:.2f}' for v in lam))
    return lam
