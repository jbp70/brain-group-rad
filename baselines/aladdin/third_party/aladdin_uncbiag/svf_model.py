# Copyright the Aladdin authors (https://github.com/uncbiag/Aladdin), Apache License 2.0
# (see LICENSE in this folder).
#
# MODIFIED FILE. Source: code/atlas_models.py of https://github.com/uncbiag/Aladdin at commit
# 19eed35ba5e1c0255ffdd32398f275d7a69e2f7d (classes conv_bn_rel and SVF_resid only; FcRel dropped).
# Module names and their registration order are unchanged, so state_dict keys equal upstream's.
# Modifications by the brain-group-rad authors:
#   (a) SVF_resid.__init__(img_sz, bn=False, int_steps=7) without the `args` namespace; the
#       identity map is a non-persistent buffer (register_buffer(..., persistent=False)) instead of
#       gen_identity_map(...).cuda(args.gpu), so it follows model.to(device) and is not in the
#       state_dict (upstream keeps it as a plain attribute, also not in the state_dict);
#       int_steps is an argument (default 7 = upstream's hardcoded value);
#   (b) forward() is split into _body(x) -> flow (the verbatim conv path) and
#       integrate(flow) -> (pos_flow, neg_flow) (the verbatim scaling-and-squaring loop);
#       forward(x) = integrate(_body(x));
#   (c) integrate() casts the flow to float32 and runs under autocast(enabled=False), so the
#       integration stays float32 when the body runs under mixed precision (a no-op in float32);
#   (d) attribute grad_checkpoint (default False): when True and gradients are enabled, _body and
#       every integration step run through torch.utils.checkpoint (recomputed in the backward).
import inspect

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from .utils import Bilinear, gen_identity_map


dim = 3
Conv = nn.Conv2d if dim == 2 else nn.Conv3d
MaxPool = nn.MaxPool2d if dim == 2 else nn.MaxPool3d
ConvTranspose = nn.ConvTranspose2d if dim == 2 else nn.ConvTranspose3d
BatchNorm = nn.BatchNorm2d if dim == 2 else nn.BatchNorm3d
conv = F.conv2d if dim == 2 else F.conv3d

# MODIFIED (c, d): torch 1.8 .. 2.x compatibility helpers.
_CKPT_HAS_REENTRANT = "use_reentrant" in inspect.signature(torch.utils.checkpoint.checkpoint).parameters


def checkpoint(fn, *args):
    """torch.utils.checkpoint with use_reentrant=False where supported (torch >= 1.11)."""
    if _CKPT_HAS_REENTRANT:
        return torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False)
    return torch.utils.checkpoint.checkpoint(fn, *args)


def autocast_off(device_type="cuda"):
    """Context manager that disables autocast (torch.autocast if present, else torch.cuda.amp)."""
    if hasattr(torch, "autocast"):
        return torch.autocast(device_type=device_type, enabled=False)
    return torch.cuda.amp.autocast(enabled=False)


class conv_bn_rel(nn.Module):
    """
    conv + bn (optional) + relu

    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, active_unit='relu', same_padding=False,
                 bn=False, reverse=False, group=1, dilation=1):
        super(conv_bn_rel, self).__init__()
        padding = int((kernel_size - 1) / 2) if same_padding else 0
        if not reverse:
            self.conv = Conv(in_channels, out_channels, kernel_size, stride, padding=padding, groups=1, dilation=1)
        else:
            self.conv = ConvTranspose(in_channels, out_channels, kernel_size, stride, padding=padding, groups=1, dilation=1)

        self.bn = BatchNorm(out_channels) if bn else None #, eps=0.0001, momentum=0, affine=True
        if active_unit == 'relu':
            self.active_unit = nn.ReLU(inplace=True)
        elif active_unit == 'elu':
            self.active_unit = nn.ELU(inplace=True)
        elif active_unit == 'leaky_relu':
            self.active_unit = nn.LeakyReLU(inplace=True)
        else:
            self.active_unit = None

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.active_unit is not None:
            x = self.active_unit(x)
        return x


class SVF_resid(nn.Module):
    def __init__(self, img_sz, bn=False, int_steps=7):
        super(SVF_resid, self).__init__()
        self.int_steps = int(int_steps)
        self.img_sz = img_sz
        self.scale = 1.0 / (2 ** self.int_steps)
        # MODIFIED (a): non-persistent buffer instead of .cuda(args.gpu)
        self.register_buffer("id_transform", gen_identity_map(self.img_sz, 1.0), persistent=False)
        self.grad_checkpoint = False  # MODIFIED (d)
        self.bilinear = Bilinear(zero_boundary=True)
        self.down_path_1 = conv_bn_rel(2, 16, 3, stride=1, active_unit='relu', same_padding=True, bn=False, group=2)
        self.down_path_2_1 = conv_bn_rel(16, 32, 3, stride=2, active_unit='relu', same_padding=True, bn=False, group=2)
        self.down_path_2_2 = conv_bn_rel(32, 32, 3, stride=1, active_unit='relu', same_padding=True, bn=False, group=2)
        self.down_path_2_3 = conv_bn_rel(32, 32, 3, stride=1, active_unit='relu', same_padding=True, bn=bn)
        self.down_path_4_1 = conv_bn_rel(32, 64, 3, stride=2, active_unit='relu', same_padding=True, bn=bn)
        self.down_path_4_2 = conv_bn_rel(64, 64, 3, stride=1, active_unit='relu', same_padding=True, bn=bn)
        self.down_path_4_3 = conv_bn_rel(64, 64, 3, stride=1, active_unit='relu', same_padding=True, bn=bn)
        self.down_path_8_1 = conv_bn_rel(64, 128, 3, stride=2, active_unit='relu', same_padding=True, bn=bn)
        self.down_path_8_2 = conv_bn_rel(128, 128, 3, stride=1, active_unit='relu', same_padding=True, bn=bn)
        self.down_path_8_3 = conv_bn_rel(128, 128, 3, stride=1, active_unit='relu', same_padding=True, bn=bn)
        self.down_path_16_1 = conv_bn_rel(128, 256, 3, stride=2, active_unit='relu', same_padding=True, bn=bn)
        self.down_path_16_2 = conv_bn_rel(256, 256, 3, stride=1, active_unit='relu', same_padding=True, bn=bn)

        # output_size = strides * (input_size-1) + kernel_size - 2*padding
        self.up_path_8_1 = conv_bn_rel(256, 128, 2, stride=2, active_unit='leaky_relu', same_padding=False, bn=bn, reverse=True)
        self.up_path_8_2 = conv_bn_rel(128 + 128, 128, 3, stride=1, active_unit='leaky_relu', same_padding=True, bn=bn)
        self.up_path_8_3 = conv_bn_rel(128, 128, 3, stride=1, active_unit='leaky_relu', same_padding=True, bn=bn)
        self.up_path_4_1 = conv_bn_rel(128, 64, 2, stride=2, active_unit='leaky_relu', same_padding=False, bn=bn, reverse=True)
        self.up_path_4_2 = conv_bn_rel(64 + 64, 32, 3, stride=1, active_unit='leaky_relu', same_padding=True, bn=bn)
        self.up_path_4_3 = conv_bn_rel(32, 32, 3, stride=1, active_unit='leaky_relu', same_padding=True, bn=bn)
        self.up_path_2_1 = conv_bn_rel(32, 32, 2, stride=2, active_unit='leaky_relu', same_padding=False, bn=bn, reverse=True)

        self.up_path_2_2 = conv_bn_rel(32 + 32, 16, 3, stride=1, active_unit='None', same_padding=True)
        self.up_path_2_3 = conv_bn_rel(16, 16, 3, stride=1, active_unit='None', same_padding=True)
        self.up_path_1_1 = conv_bn_rel(16, 16, 2, stride=2, active_unit='None', same_padding=False, bn=bn, reverse=True)
        self.up_path_1_2 = conv_bn_rel(16, 3, 3, stride=1, active_unit='None', same_padding=True)

    def weights_init(self):
        for m in self.modules():
            classname = m.__class__.__name__
            if classname.find('Conv') != -1:
                if not m.weight is None:
                    nn.init.xavier_normal_(m.weight.data)
                if not m.bias is None:
                    m.bias.data.zero_()

    def _use_ckpt(self):
        return self.grad_checkpoint and torch.is_grad_enabled()

    def _body_fn(self, x):
        # verbatim upstream forward() up to the flow
        d1 = self.down_path_1(x)
        d2_1 = self.down_path_2_1(d1)
        d2_2 = self.down_path_2_2(d2_1)
        d2_2 = d2_1 + d2_2
        d2_3 = self.down_path_2_3(d2_2)
        d2_3 = d2_1 + d2_3
        d4_1 = self.down_path_4_1(d2_3)
        d4_2 = self.down_path_4_2(d4_1)
        d4_2 = d4_1 + d4_2
        d4_3 = self.down_path_4_3(d4_2)
        d4_3 = d4_2 + d4_3
        d8_1 = self.down_path_8_1(d4_3)
        d8_2 = self.down_path_8_2(d8_1)
        d8_2 = d8_1 + d8_2
        d8_3 = self.down_path_8_3(d8_2)
        d8_3 = d8_2 + d8_3
        d16_1 = self.down_path_16_1(d8_3)
        d16_2 = self.down_path_16_2(d16_1)
        d16_2 = d16_1 + d16_2

        u8_1 = self.up_path_8_1(d16_2)
        u8_2 = self.up_path_8_2(torch.cat((d8_3, u8_1), 1))
        u8_3 = self.up_path_8_3(u8_2)
        u8_3 = u8_2 + u8_3
        u4_1 = self.up_path_4_1(u8_3)
        u4_2 = self.up_path_4_2(torch.cat((d4_3, u4_1), 1))
        u4_3 = self.up_path_4_3(u4_2)
        u4_3 = u4_2 + u4_3
        u2_1 = self.up_path_2_1(u4_3)
        u2_2 = self.up_path_2_2(torch.cat((d2_3, u2_1), 1))
        output = self.up_path_2_3(u2_2)

        flow = self.up_path_1_2(self.up_path_1_1(output))
        return flow

    def _body(self, x):
        """MODIFIED (b, d): conv path -> stationary velocity field [B, 3, X, Y, Z]."""
        if self._use_ckpt():
            return checkpoint(self._body_fn, x)
        return self._body_fn(x)

    def _int_step(self, pos_flow, neg_flow):
        # verbatim body of the upstream integration loop
        pos_deform_field = pos_flow + self.id_transform
        neg_deform_field = neg_flow + self.id_transform
        pos_flow_1 = self.bilinear(pos_flow, pos_deform_field)
        neg_flow_1 = self.bilinear(neg_flow, neg_deform_field)
        pos_flow = pos_flow_1 + pos_flow
        neg_flow = neg_flow_1 + neg_flow
        return pos_flow, neg_flow

    def integrate(self, flow):
        """MODIFIED (b, c, d): scaling and squaring of +flow / -flow in float32.
        Returns (pos_flow, neg_flow), displacements in normalised [-1, 1] coordinates."""
        with autocast_off(flow.device.type):
            flow = flow.float()
            pos_flow = flow * self.scale
            neg_flow = -flow * self.scale
            for _ in range(self.int_steps):
                if self._use_ckpt():
                    pos_flow, neg_flow = checkpoint(self._int_step, pos_flow, neg_flow)
                else:
                    pos_flow, neg_flow = self._int_step(pos_flow, neg_flow)
        return pos_flow, neg_flow

    def forward(self, x):
        return self.integrate(self._body(x))
