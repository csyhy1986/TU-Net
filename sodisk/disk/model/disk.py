import torch
from disk.unets import Unet, thin_setup
from disk.model.detector import Detector
# from disk.unets.hybrid_unet import HybridUnet
from disk.unets.twin_unetv1 import TiwnUNetV1 as TiwnUNetV1
# from disk.unets.double_unetv2 import DoubleUNetV2 as DUnetv2
# from disk.unets.double_unetv3 import DoubleUNetV3 as DUnetv3
# from disk.unets.double_unetv5 import DoubleUNetV5 as DUnetv5


DEFAULT_SETUP = {**thin_setup, 'bias': True, 'padding': True}

class DISK(torch.nn.Module):
    def __init__(
        self,
        desc_dim=128,
        window=8,
        setup=DEFAULT_SETUP,
        kernel_size=5,
        cfg = None,
    ):
        super(DISK, self).__init__()

        self.cfg = cfg
        self.desc_dim = desc_dim
        # self.unet_sar = Unet(
        #     in_features=3, size=kernel_size,
        #     down=[16, 32, 64, 64, 64],
        #     up=[64, 64, 64, desc_dim+1],
        #     setup=setup,
        # )

        # self.unet_opt = Unet(
        #     in_features=3, size=kernel_size,
        #     down=[16, 32, 64, 64, 64],
        #     up=[64, 64, 64, desc_dim+1],
        #     setup=setup,
        # )

        if self.cfg  is not None:
            # if self.cfg.model_name == "hybrid_unet":
            #     self.unet = HybridUnet(
            #         in_features=3,
            #         down=[16, 32, 64, 128],
            #         up=[64, 32, 128],
            #         size=5,)
            if self.cfg.model_name == "twin_unet_v1":
                self.unet = TiwnUNetV1(
                    in_features=3,
                    down=[16, 32, 64, 64, 64],
                    up=[64, 64, 64, desc_dim + 1],
                    size=5,
                    # setup=setup,
                    desc_dim=desc_dim,
                    use_reliability=True,
                    num_cross_heads=4,       # down[-1] = 64, divisible by 4
                    cross_mlp_ratio=2.0,
                    cross_dropout=0.0,)
            # elif self.cfg.model_name == "double_unet_v2":
            #     self.unet = DUnetv2(
            #         in_features=3,
            #         down=[16, 32, 64, 64, 64],
            #         up=[64, 64, 64, desc_dim + 1],
            #         desc_dim=desc_dim,
            #         size=5,
            #         num_cross_heads=4,
            #         modality_specific_stem=False,
            #     )
            # elif self.cfg.model_name == 'double_unet_v5':
            #         self.unet = DUnetv5(
            #         in_features=3,
            #         down=[16, 32, 64, 64, 64],
            #         up=[64, 64, 64, desc_dim + 1],
            #         size=5,
            #         desc_dim=desc_dim,
            #         use_reliability=True,
            #         num_cross_heads=4,       # down[-1] = 64, divisible by 4
            #         cross_mlp_ratio=2.0,
            #         cross_dropout=0.0,
            #         use_decoder_cross_attention=True,
            #         num_decoder_cross_heads=4,
            #     )
            # elif self.cfg.model_name == "double_unet_v3":
            #         self.unet = DUnetv3(
            #             in_features=3,
            #             down=[16, 32, 64, 64, 64],
            #             up=[64, 64, 64, desc_dim + 1],
            #             size=5,
            #             desc_dim=desc_dim,
            #             use_reliability=True,
            #             num_cross_heads=4,       # down[-1] = 64, divisible by 4
            #             cross_mlp_ratio=2.0,
            #             cross_dropout=0.0,
            #             use_decoder_cross_attention=True,
            #             num_decoder_cross_heads=4,
            #         )
            else:
                self.unet = Unet(
                    in_features=3, size=kernel_size,
                    down=[16, 32, 64, 64, 64],
                    up=[64, 64, 64, desc_dim+1],
                    setup=setup,
                )

        self.detector = Detector(window=window)

    def _combined_logits(self, aux):
        h, r = aux['heatmap_logits'], aux['reliability_logits']
        zeros = torch.zeros_like(h)
        return h + r - torch.logsumexp(torch.stack([zeros, h, r], dim=0), dim=0)

    def _split(self, unet_output):
        '''
        Splits the raw Unet output into descriptors and detection heatmap.
        '''
        assert unet_output.shape[1] == self.desc_dim + 1

        descriptors = unet_output[:, :self.desc_dim]
        heatmap     = unet_output[:, self.desc_dim:]

        return descriptors, heatmap

    def features(
        self,
        images_sar,
        images_opt,
        kind='rng',
        **kwargs
    ):
        ''' allowed values for `kind`:
            * rng
            * nms
        '''

        B = images_sar.shape[0]
        try:
            if self.cfg.model_name == "twin_unet_v1":
                packed_sar, packed_opt = self.unet(images_sar, images_opt, return_aux=False)
                descriptors_sar, heatmaps_sar = self._split(packed_sar)
                descriptors_opt, heatmaps_opt = self._split(packed_opt)
            else:
                descriptors_sar, heatmaps_sar = self._split(self.unet(images_sar))
                descriptors_opt, heatmaps_opt = self._split(self.unet(images_opt))
        except RuntimeError as e:
            if 'Trying to downsample' in str(e):
                msg = ('U-Net failed because the input is of wrong shape. With '
                       'a n-step U-Net (n == 4 by default), input images have '
                       'to have height and width as multiples of 2^n (16 by '
                       'default).')
                raise RuntimeError(msg) from e
            else:
                raise

        keypoints_sar = {
            'rng': self.detector.sample,
            'nms': self.detector.nms,
        }[kind](heatmaps_sar, **kwargs)

        keypoints_opt = {
            'rng': self.detector.sample,
            'nms': self.detector.nms,
        }[kind](heatmaps_opt, **kwargs)

        sar_feats = []
        opt_feats = []
        for i in range(B):
            sar_feats.append(keypoints_sar[i].merge_with_descriptors(descriptors_sar[i]))
            opt_feats.append(keypoints_opt[i].merge_with_descriptors(descriptors_opt[i]))

        return sar_feats, opt_feats
