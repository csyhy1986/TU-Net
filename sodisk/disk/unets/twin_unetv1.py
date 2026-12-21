import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.checkpoint import checkpoint
from disk.unets.attention_gate_conv import AttentionGate as sc_attention


class NoOp(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, x):
        return x


class AttentionGate(nn.Module):
    """
    Lightweight gate used only on same-image U-Net skip features.
    It does not exchange information between image A and image B.
    """
    def __init__(self, n_features):
        super().__init__()
        self.seq = nn.Sequential(
            nn.Conv2d(n_features, n_features, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, inp):
        return self.seq(inp) * inp


class ResizeUpsample(nn.Module):
    """Bilinear upsampling to an exact target spatial size."""
    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, x, size=None):
        if size is None:
            return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class BlurDownsample(nn.Module):
    """Anti-aliased 2x downsampling with a fixed 3x3 binomial filter."""
    def __init__(self, *args, **kwargs):
        super().__init__()
        kernel = torch.tensor(
            [[1.0, 2.0, 1.0],
             [2.0, 4.0, 2.0],
             [1.0, 2.0, 1.0]],
            dtype=torch.float32,
        ) / 16.0
        self.register_buffer("kernel", kernel[None, None])

    def forward(self, x):
        channels = x.size(1)
        weight = self.kernel.repeat(channels, 1, 1, 1)
        x = F.pad(x, (1, 1, 1, 1), mode="reflect")
        return F.conv2d(x, weight, stride=2, groups=channels)


def checkpointed(cls):
    """Wrap a module class with activation checkpointing for positional tensor inputs."""
    assert issubclass(cls, nn.Module)

    class Checkpointed(cls):
        def forward(self, *args, **kwargs):
            parent_forward = super(Checkpointed, self).forward
            if kwargs:
                # PyTorch checkpoint does not safely preserve arbitrary kwargs in this wrapper.
                return parent_forward(*args, **kwargs)
            if any(torch.is_tensor(arg) and arg.requires_grad for arg in args):
                return checkpoint(parent_forward, *args, use_reentrant=False)
            return parent_forward(*args)

    return Checkpointed


class Conv(nn.Sequential):
    """
    Pre-activation convolution used by the encoder, decoder, and output trunk.
    This class is intentionally NOT used inside CrossAttentionBottleneck.
    """
    def __init__(self, in_, out_, size, setup=None, dilation=1):
        setup = {} if setup is None else dict(setup)

        norm = setup["norm"](in_)
        nonl = setup["gate"](in_)
        dropout = setup["dropout"]()

        bias = setup.get("bias", True)
        use_padding = setup.get("padding", False)
        pad_mode = setup.get("pad_mode", "zeros")

        if use_padding:
            pad = dilation * (size // 2)
            if pad_mode == "reflect" and pad > 0:
                conv = nn.Conv2d(in_, out_, size, padding=0, dilation=dilation, bias=bias)
                super().__init__(norm, nonl, dropout, nn.ReflectionPad2d(pad), conv)
                return
            if pad_mode == "replicate" and pad > 0:
                conv = nn.Conv2d(in_, out_, size, padding=0, dilation=dilation, bias=bias)
                super().__init__(norm, nonl, dropout, nn.ReplicationPad2d(pad), conv)
                return
            padding = pad
        else:
            padding = 0

        conv = nn.Conv2d(in_, out_, size, padding=padding, dilation=dilation, bias=bias)
        super().__init__(norm, nonl, dropout, conv)


class ResidualDownBlock(nn.Module):
    """Residual encoder block; all blocks except the first start with 2x downsampling."""
    def __init__(self, in_, out_, size=5, name=None, is_first=False, setup=None):
        super().__init__()
        self.name = name

        if is_first:
            self.downsample = NoOp()
            conv1_setup = {**setup, "gate": NoOp, "norm": NoOp}
        else:
            self.downsample = setup["downsample"](in_, size, setup=setup)
            conv1_setup = setup

        self.conv1 = Conv(in_, out_, size, setup=conv1_setup)
        self.conv2 = Conv(out_, out_, size, setup=setup)
        self.proj = NoOp() if in_ == out_ else nn.Conv2d(in_, out_, kernel_size=1, bias=False)

    def forward(self, inp):
        x = self.downsample(inp)
        residual = self.proj(x)
        x = self.conv1(x)
        x = self.conv2(x)
        return x + residual


class ResidualUpBlock(nn.Module):
    """
    Residual decoder block.
    The skip gate operates only on the skip tensor from the same image branch.
    """
    def __init__(self, bottom_, horizontal_, out_, size=5, name=None, setup=None):
        super().__init__()
        self.name = name
        self.cat_ = bottom_ + horizontal_

        self.upsample = setup["upsample"](bottom_, size, setup=setup)
        self.skip_gate = AttentionGate(horizontal_) if setup.get("gated", True) else NoOp()
        # self.skip_gate = sc_attention(horizontal_, dilation=2) if setup.get("gated", True) else NoOp()

        self.conv1 = Conv(self.cat_, out_, size, setup=setup)
        self.conv2 = Conv(out_, out_, size, setup=setup)
        self.proj = nn.Conv2d(self.cat_, out_, kernel_size=1, bias=False)

    def forward(self, bot, hor):
        bot_big = self.upsample(bot, size=hor.shape[-2:])
        hor = self.skip_gate(hor)

        combined = torch.cat([bot_big, hor], dim=1)
        residual = self.proj(combined)

        x = self.conv1(combined)
        x = self.conv2(x)
        return x + residual


class CrossAttentionBottleneck(nn.Module):
    """
    Convolution-free, bidirectional cross-attention bottleneck.

    For input bottleneck maps F_A and F_B:
        F_A' = F_A + CrossAttention(Q=F_A, K=F_B, V=F_B) + MLP
        F_B' = F_B + CrossAttention(Q=F_B, K=F_A, V=F_A) + MLP

    Important:
      * Q/K/V projections within nn.MultiheadAttention are linear layers, not convolutions.
      * No attention is applied to any U-Net skip connection.
      * The same cross-attention weights are reused in both directions, preserving A/B symmetry.
    """
    def __init__(
        self,
        n_features,
        num_heads=4,
        mlp_ratio=2.0,
        dropout=0.0,
        name=None,
        setup=None,
    ):
        super().__init__()
        self.name = name

        if n_features % num_heads != 0:
            raise ValueError(
                f"n_features ({n_features}) must be divisible by num_heads ({num_heads})."
            )

        hidden = max(1, int(n_features * mlp_ratio))

        # Pre-normalization before Q and K/V construction.
        self.norm_query = nn.LayerNorm(n_features)
        self.norm_source = nn.LayerNorm(n_features)

        # This contains learned LINEAR Q/K/V and output projections only.
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=n_features,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        # Per-token MLP, also convolution-free.
        self.norm_mlp = nn.LayerNorm(n_features)
        self.mlp = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_features),
            nn.Dropout(dropout),
        )

        # Learnable residual scales. Initialized at 1 to avoid suppressing attention gradients.
        self.attn_scale = nn.Parameter(torch.ones(1))
        self.mlp_scale = nn.Parameter(torch.ones(1))

    @staticmethod
    def _to_tokens(feature_map):
        # [B, C, H, W] -> [B, H*W, C]
        return feature_map.flatten(2).transpose(1, 2)

    @staticmethod
    def _to_map(tokens, height, width):
        # [B, H*W, C] -> [B, C, H, W]
        return tokens.transpose(1, 2).reshape(tokens.size(0), tokens.size(2), height, width)

    def _update_query_branch(self, query_map, source_map):
        """Update query_map from source_map through Q(query), K/V(source)."""
        _, _, height, width = query_map.shape

        query_tokens = self._to_tokens(query_map)
        source_tokens = self._to_tokens(source_map)

        q = self.norm_query(query_tokens)
        kv = self.norm_source(source_tokens)

        attended, _ = self.cross_attention(
            query=q,
            key=kv,
            value=kv,
            need_weights=False,
        )

        tokens = query_tokens + self.attn_scale * attended
        tokens = tokens + self.mlp_scale * self.mlp(self.norm_mlp(tokens))
        return self._to_map(tokens, height, width)

    def forward(self, f_a, f_b):
        if f_a.ndim != 4 or f_b.ndim != 4:
            raise ValueError("CrossAttentionBottleneck expects two tensors of shape [B, C, H, W].")
        if f_a.size(0) != f_b.size(0):
            raise ValueError("Image A and image B must have the same batch size.")
        if f_a.size(1) != f_b.size(1):
            raise ValueError("Image A and image B bottleneck features must have the same channel count.")

        # Bidirectional cross-attention. Spatial dimensions may differ because MHA supports
        # query and source sequences with different token counts.
        f_a_out = self._update_query_branch(query_map=f_a, source_map=f_b)
        f_b_out = self._update_query_branch(query_map=f_b, source_map=f_a)
        return f_a_out, f_b_out


improved_fat_setup = {
    "gate": nn.PReLU,
    "norm": nn.InstanceNorm2d,
    "upsample": ResizeUpsample,
    "downsample": BlurDownsample,
    "down_block": ResidualDownBlock,
    "up_block": ResidualUpBlock,
    "dropout": NoOp,
    "padding": True,
    "pad_mode": "reflect",
    "bias": True,
    "gated": True,
}


class TiwnUNetV1(nn.Module):
    """
    Paired Hybrid U-Net for image matching.

    Workflow:
        image A -> shared encoder -> F_A --cross-attends with F_B--> F_A' -> decoder A
        image B -> shared encoder -> F_B --cross-attends with F_A--> F_B' -> decoder B

    Cross-attention appears ONLY at the bottleneck. Every decoder uses only its own
    branch's gated skip connections.

    Calling convention:
        packed_a, packed_b = model(image_a, image_b)

    Packed output shape for each image:
        [B, desc_dim + 1, H, W]
        [:, :desc_dim] = L2-normalized descriptors
        [:, desc_dim:] = heatmap logits
    """
    def __init__(
        self,
        in_features=1,
        up=None,
        down=None,
        size=5,
        setup=improved_fat_setup,
        desc_dim=None,
        use_reliability=True,
        num_cross_heads=4,
        cross_mlp_ratio=2.0,
        cross_dropout=0.0,
    ):
        super().__init__()

        if up is None or down is None:
            raise ValueError("`up` and `down` must be provided.")
        if len(down) != len(up) + 1:
            raise ValueError("`down` must contain exactly one more item than `up`.")

        if desc_dim is None:
            if up[-1] < 2:
                raise ValueError("`up[-1]` must be at least 2: descriptor channels + heatmap.")
            desc_dim = up[-1] - 1

        self.up = list(up)
        self.down = list(down)
        self.in_features = in_features
        self.desc_dim = desc_dim
        self.use_reliability = use_reliability

        DownBlock = setup["down_block"]
        UpBlock = setup["up_block"]
        if setup.get("checkpointed", False):
            DownBlock = checkpointed(DownBlock)
            UpBlock = checkpointed(UpBlock)

        # -------------------- Shared encoder --------------------
        down_dims = [in_features] + self.down
        self.path_down = nn.ModuleList()
        for i, (d_in, d_out) in enumerate(zip(down_dims[:-1], down_dims[1:])):
            self.path_down.append(
                DownBlock(
                    d_in,
                    d_out,
                    size=size,
                    name=f"down_{i}",
                    setup=setup,
                    is_first=(i == 0),
                )
            )

        # ---------------- Cross-attention bottleneck -------------
        # There is no Conv/Conv2d inside this module.
        self.context = CrossAttentionBottleneck(
            n_features=self.down[-1],
            num_heads=num_cross_heads,
            mlp_ratio=cross_mlp_ratio,
            dropout=cross_dropout,
            name="cross_attention_context",
            setup=setup,
        )

        # -------------------- Shared decoder --------------------
        bot_dims = [self.down[-1]] + self.up[:-1]
        hor_dims = down_dims[-2::-1]
        self.path_up = nn.ModuleList()
        for i, (d_bot, d_hor, d_out) in enumerate(zip(bot_dims, hor_dims, self.up)):
            self.path_up.append(
                UpBlock(
                    d_bot,
                    d_hor,
                    d_out,
                    size=size,
                    name=f"up_{i}",
                    setup=setup,
                )
            )

        self.pre_head = nn.Sequential(
            Conv(self.up[-1], self.up[-1], size, setup=setup),
            Conv(self.up[-1], self.up[-1], 3, setup=setup),
        )

        self.desc_head = nn.Conv2d(self.up[-1], self.desc_dim, kernel_size=1, bias=True)
        self.heat_head = nn.Conv2d(self.up[-1], 1, kernel_size=1, bias=True)
        self.rel_head = (
            nn.Conv2d(self.up[-1], 1, kernel_size=1, bias=True)
            if use_reliability
            else None
        )

        self.n_params = sum(param.numel() for param in self.parameters())

    def _validate_input(self, inp, name):
        if inp.ndim != 4:
            raise ValueError(f"{name} must have shape [B, C, H, W], got {tuple(inp.shape)}.")
        if inp.size(1) != self.in_features:
            raise ValueError(
                f"{name} has {inp.size(1)} channels, but this model expects {self.in_features}."
            )

    def encode(self, inp):
        """Return encoder features: [input, down_0, ..., bottleneck]."""
        features = [inp]
        for layer in self.path_down:
            features.append(layer(features[-1]))
        return features

    def decode(self, bottleneck, encoder_features):
        """
        Decode a cross-attended bottleneck with only this branch's own skip features.
        AttentionGate is retained inside each ResidualUpBlock.
        """
        x = bottleneck
        same_image_skips = encoder_features[-2::-1]
        for layer, skip in zip(self.path_up, same_image_skips):
            x = layer(x, skip)
        return self.pre_head(x)

    def _make_output(self, z):
        desc = self.desc_head(z)
        desc = F.normalize(desc, p=2, dim=1, eps=1e-8)
        heat_logits = self.heat_head(z)
        reliability_logits = self.rel_head(z) if self.rel_head is not None else None
        packed = torch.cat([desc, heat_logits], dim=1)
        return packed, heat_logits, reliability_logits

    def forward_pair(self, inp_a, inp_b, return_aux=False):
        """
        Process a matched pair of images.

        Args:
            inp_a: [B, C, H, W] image A.
            inp_b: [B, C, H, W] image B.
            return_aux: whether to return heatmap/reliability logits in addition to packed outputs.

        Returns:
            return_aux=False:
                packed_a, packed_b
            return_aux=True:
                packed_a, packed_b, aux
                aux = {
                    "A": {"heatmap_logits": ..., "reliability_logits": ...},
                    "B": {"heatmap_logits": ..., "reliability_logits": ...},
                }
        """
        self._validate_input(inp_a, "inp_a")
        self._validate_input(inp_b, "inp_b")
        if inp_a.size(0) != inp_b.size(0):
            raise ValueError("inp_a and inp_b must have the same batch size.")

        # 1. Separate, shared-weight encoders.
        features_a = self.encode(inp_a)
        features_b = self.encode(inp_b)

        # 2. Cross-attention ONLY at the deepest level.
        bottleneck_a, bottleneck_b = self.context(features_a[-1], features_b[-1])

        # 3. Separate decoders with same-image gated skip connections only.
        z_a = self.decode(bottleneck_a, features_a)
        z_b = self.decode(bottleneck_b, features_b)

        packed_a, heat_a, rel_a = self._make_output(z_a)
        packed_b, heat_b, rel_b = self._make_output(z_b)

        if not return_aux:
            return packed_a, packed_b

        aux = {
            "A": {"heatmap_logits": heat_a},
            "B": {"heatmap_logits": heat_b},
        }
        if rel_a is not None:
            aux["A"]["reliability_logits"] = rel_a
            aux["B"]["reliability_logits"] = rel_b

        return packed_a, packed_b, aux

    def forward(self, inp_a, inp_b, return_aux=False):
        """Alias for forward_pair, so call model(image_a, image_b)."""
        return self.forward_pair(inp_a, inp_b, return_aux=return_aux)


if __name__ == "__main__":
    # Example based on your usual configuration.
    device = "cuda" if torch.cuda.is_available() else "cpu"

    desc_dim = 128
    model = TiwnUNetV1(
        in_features=3,
        down=[16, 32, 64, 64, 64],
        up=[64, 64, 64, desc_dim + 1],
        size=5,
        setup=improved_fat_setup,
        desc_dim=desc_dim,
        use_reliability=True,
        num_cross_heads=4,       # down[-1] = 64, divisible by 4
        cross_mlp_ratio=2.0,
        cross_dropout=0.0,
    ).to(device)

    # A and B must correspond pairwise along the batch dimension.
    image_a = torch.randn(2, 3, 512, 512, device=device)
    image_b = torch.randn(2, 3, 512, 512, device=device)

    packed_a, packed_b, aux = model(image_a, image_b, return_aux=True)

    print("Number of parameters:", model.n_params)
    print("packed_a:", packed_a.shape)  # [2, 129, 512, 512]
    print("packed_b:", packed_b.shape)  # [2, 129, 512, 512]
    print("heatmap A:", aux["A"]["heatmap_logits"].shape)  # [2, 1, 512, 512]
    print("reliability A:", aux["A"]["reliability_logits"].shape)  # [2, 1, 512, 512]
