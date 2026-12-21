import torch
import numpy as np

from disk import MatchDistribution
from disk.model import ConsistentMatcher

class Reinforce:
    def __init__(self, reward, lm_kp):
        self.reward = reward
        self.lm_kp   = lm_kp

    def _loss_for_pair(self, match_dist: MatchDistribution, m12):
        elementwise_rewards, label = self.reward(
            match_dist.features_1().kp,
            match_dist.features_2().kp,
            m12
        )

        with torch.no_grad():
            # we don't want to backpropagate through this
            sample_p = match_dist.dense_p() # [N, M]
            sample_distances = match_dist.dense_distances()

        sample_logp = match_dist.dense_logp() # [N, M]

        # [N, M]
        kps_logp    = match_dist.features_1().kp_logp.reshape(-1, 1) \
                    + match_dist.features_2().kp_logp.reshape(1, -1)

        # scalar, used for introducing the lm_kp penalty
        sample_lp_flat = match_dist.features_1().kp_logp.sum() \
                       + match_dist.features_2().kp_logp.sum()
        
        # [N, M], p * logp of sampling a pair
        sample_plogp = sample_p * (sample_logp + kps_logp)

        reinforce  = (elementwise_rewards * sample_plogp).sum()
        kp_penalty = self.lm_kp * sample_lp_flat
        #loss = -((elementwise_rewards * sample_plogp).sum() \
        #         + self.lm_kp * sample_lp_flat.sum())

        loss = -reinforce - kp_penalty

        n_keypoints = match_dist.shape[0] + match_dist.shape[1]
        exp_n_pairs = sample_p.sum().item()
        exp_matches = (sample_p * elementwise_rewards).sum().item()
        exp_reward  =  exp_matches + self.lm_kp * n_keypoints

        sample_distances_pos_avg = (sample_distances*label).sum()/label.sum()
        sample_distances_neg_avg = (sample_distances*(~label)).sum()/(~label).sum()

        stats = {
            'reward'     : exp_reward,
            'n_keypoints': n_keypoints,
            'n_pairs'    : exp_n_pairs,
            'exp_m_r'    : exp_matches,
            'loss'       : 0.0,
            'label'      : label,
            'pdist_avg'  : sample_distances_pos_avg,
            'ndist_avg'  : sample_distances_neg_avg,
        }

        return loss, stats

    def get_match_status(
        self,
        sar_feats,
        opt_feats,
        M1_2,
        matcher: ConsistentMatcher,
    ):
        '''
        This method performs BOTH forward and backward pass for the network
        (calling loss.backward() is not necessary afterwards).

        For every pair of covisible images we create a feature match matrix
        which is memory-consuming. In a standard forward -> backward PyTorch
        workflow, those would be all computed (forward pass), then the loss
        would be computed and finally backpropagation would be ran. In our
        case, since we don't need the matrices to stick around, we backprop
        through matching of each image pair on-the-fly, accumulating the
        gradients at Features level. Then, we finally backpropagate from
        Features down to network parameters.
        '''
        assert len(sar_feats) == len(opt_feats)
        N_scenes = len(sar_feats)
        stats = np.zeros((N_scenes), dtype=object)

        # we process each scene in batch independently
        stats = []
        total_loss = 0
        for i_scene in range(N_scenes):
            features1, features2 = sar_feats[i_scene], opt_feats[i_scene]
            if features1.n != 0 and features2.n != 0:
                m12 = M1_2[i_scene]
                match_dist = matcher.match_pair(features1, features2)
                loss, stats_ = self._loss_for_pair(match_dist, m12)
                total_loss = total_loss + loss
                stats.append(stats_)

        return total_loss/len(stats_), stats
