"""Configurable convolutional replacement for DoubleUNetV1.AttentionGate.

Installation:
    from attention_gate_conv import AttentionGate
Delete the old AttentionGate class when importing this replacement. The
existing AttentionGate(horizontal_) call remains valid.

Order choices:
    spatial_first:   spatial kxk -> GELU -> pointwise 1x1  (default)
    pointwise_first: pointwise 1x1 -> GELU -> spatial kxk

Spatial group choices:
    spatial_groups=1           standard convolution, matching the user's
                              previously specified one-group spatial stage
    spatial_groups="depthwise" one kernel per input channel (groups=C, default)
    spatial_groups=g           grouped convolution, where positive g divides C

Pointwise convolution always uses groups=1. Both layers preserve C, H, W;
there is no identity bypass, final sigmoid, or multiplication by the original
input. This refines same-image skip features before decoder concatenation.
ECA is optional and disabled by default.

In the integrated model, configure all skip blocks through setup keys:
    skip_spatial_kernel_size, skip_spatial_groups, skip_conv_order,
    skip_spatial_dilation, skip_use_eca, skip_eca_kernel_size.

Example of true depthwise mode:
    gate = AttentionGate(64, spatial_groups="depthwise", order="spatial_first")

Old checkpoints may be warm-started with strict=False when all tensor shapes
match; new spatial weights need training. Recreate the optimizer. Order and
group settings must be retained with the checkpoint configuration.
"""

import torch
import torch.nn as nn


class ECAChannelAttention(nn.Module):
    """Optional GAP -> channel-axis Conv1d -> sigmoid -> channel weighting."""

    def __init__(self, kernel_size=3):
        super().__init__()
        if not isinstance(kernel_size, int) or kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("ECA kernel_size must be a positive odd integer.")
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(
            1, 1, kernel_size=kernel_size,
            padding=kernel_size // 2, bias=False,
        )

    def channel_weights(self, features):
        """Return [B, C, 1, 1] channel weights; no tensors are cached on the module."""
        if features.ndim != 4:
            raise ValueError("ECA expects a feature tensor with shape [B, C, H, W].")
        descriptor = self.pool(features).flatten(2).transpose(1, 2)
        return self.conv(descriptor).transpose(1, 2).unsqueeze(-1).sigmoid()

    def forward(self, features):
        return features * self.channel_weights(features)


class AttentionGate(nn.Module):
    """Legacy class name for a shape-preserving convolutional skip refiner.

    The default spatial stage is depthwise (groups=C); pass spatial_groups=1
    for standard convolution. A GELU
    between the convolutions supplies nonlinear modeling for either order.

    No InstanceNorm is applied directly before optional ECA, preserving the
    per-channel mean signal needed by its global average pooling.
    """

    def __init__(self, n_features, spatial_kernel_size=3, *, spatial_groups="depthwise",
                 order="spatial_first", dilation=1, use_eca=False,
                 eca_kernel_size=3):
        super().__init__()
        if not isinstance(n_features, int) or n_features < 1:
            raise ValueError("n_features must be a positive integer.")
        if (not isinstance(spatial_kernel_size, int)
                or spatial_kernel_size < 1 or spatial_kernel_size % 2 == 0):
            raise ValueError("spatial_kernel_size must be a positive odd integer.")
        if not isinstance(dilation, int) or dilation < 1:
            raise ValueError("dilation must be a positive integer.")
        groups = n_features if spatial_groups == "depthwise" else spatial_groups
        if not isinstance(groups, int) or groups < 1 or n_features % groups != 0:
            raise ValueError("spatial_groups must be 'depthwise' or a positive divisor of n_features.")
        if order not in ("spatial_first", "pointwise_first"):
            raise ValueError("order must be 'spatial_first' or 'pointwise_first'.")

        self.n_features = n_features
        self.order = order
        self.spatial_groups = groups
        self.use_eca = bool(use_eca)
        self.spatial = nn.Conv2d(
            n_features, n_features, kernel_size=spatial_kernel_size,
            stride=1, padding=dilation * (spatial_kernel_size // 2),
            dilation=dilation, groups=groups, bias=False,
        )
        self.pointwise = nn.Conv2d(
            n_features, n_features, kernel_size=1,
            stride=1, padding=0, groups=1, bias=False,
        )
        self.activation = nn.GELU()
        self.eca = ECAChannelAttention(eca_kernel_size) if self.use_eca else nn.Identity()

    def forward(self, inp):
        if inp.ndim != 4 or inp.size(1) != self.n_features:
            raise ValueError(
                f"AttentionGate expects [B, {self.n_features}, H, W], "
                f"got {tuple(inp.shape)}."
            )
        if self.order == "spatial_first":
            features = self.pointwise(self.activation(self.spatial(inp)))
        else:
            features = self.spatial(self.activation(self.pointwise(inp)))
        return self.eca(features)

    def extra_repr(self):
        return (f"channels={self.n_features}, order={self.order!r}, "
                f"spatial_groups={self.spatial_groups}, use_eca={self.use_eca}")


if __name__ == "__main__":
    skip = torch.randn(2, 64, 31, 45, requires_grad=True)
    for mode in (1, "depthwise"):
        for order in ("spatial_first", "pointwise_first"):
            gate = AttentionGate(64, spatial_groups="depthwise", order=order)
            out = gate(skip)
            out.square().mean().backward()
            print(f"groups={gate.spatial_groups}, order={order}, shape={tuple(out.shape)}")
