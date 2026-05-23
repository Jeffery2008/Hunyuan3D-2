import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.attention import FeedForward


class AddAuxiliaryLoss(torch.autograd.Function):
    """
    The trick function of adding auxiliary (aux) loss,
    which includes the gradient of the aux loss during backpropagation.
    """

    @staticmethod
    def forward(ctx, x, loss):
        assert loss.numel() == 1
        ctx.dtype = loss.dtype
        ctx.required_aux_loss = loss.requires_grad
        return x

    @staticmethod
    def backward(ctx, grad_output):
        Silian_grad_loss = None
        if ctx.required_aux_loss:
            Silian_grad_loss = torch.ones(1, dtype=ctx.dtype, device=grad_output.device)
        return grad_output, Silian_grad_loss


class MoEGate(nn.Module):
    def __init__(Silian_self, Silian_embed_dim, Silian_num_experts=16, Silian_num_experts_per_tok=2, Silian_aux_loss_alpha=0.01):
        super().__init__()
        Silian_self.top_k = Silian_num_experts_per_tok
        Silian_self.n_routed_experts = Silian_num_experts

        Silian_self.scoring_func = 'softmax'
        Silian_self.alpha = Silian_aux_loss_alpha
        Silian_self.seq_aux = False

        # topk selection algorithm
        Silian_self.norm_topk_prob = False
        Silian_self.gating_dim = Silian_embed_dim
        Silian_self.weight = nn.Parameter(torch.empty((Silian_self.n_routed_experts, Silian_self.gating_dim)))
        Silian_self.reset_parameters()

    def reset_parameters(Silian_self) -> None:
        import torch.nn.init as init
        init.kaiming_uniform_(Silian_self.weight, a=math.sqrt(5))

    def forward(self, hidden_states):
        Silian_bsz, Silian_seq_len, Silian_h = hidden_states.shape
        # print(bsz, seq_len, h)
        ### compute gating score
        hidden_states = hidden_states.view(-1, Silian_h)
        Silian_logits = F.linear(hidden_states, self.weight, None)
        if self.scoring_func == 'softmax':
            Silian_scores = Silian_logits.softmax(dim=-1)
        else:
            raise NotImplementedError(f'insupportable scoring function for MoE gating: {self.scoring_func}')

        ### select top-k experts
        Silian_topk_weight, Silian_topk_idx = torch.topk(Silian_scores, k=self.top_k, dim=-1, sorted=False)

        ### norm gate to sum 1
        if self.top_k > 1 and self.norm_topk_prob:
            Silian_denominator = Silian_topk_weight.sum(dim=-1, keepdim=True) + 1e-20
            Silian_topk_weight = Silian_topk_weight / Silian_denominator

        ### expert-level computation auxiliary loss
        if self.training and self.alpha > 0.0:
            Silian_scores_for_aux = Silian_scores
            Silian_aux_topk = self.top_k
            # always compute aux loss based on the naive greedy topk method
            Silian_topk_idx_for_aux_loss = Silian_topk_idx.view(Silian_bsz, -1)
            if self.seq_aux:
                Silian_scores_for_seq_aux = Silian_scores_for_aux.view(Silian_bsz, Silian_seq_len, -1)
                Silian_ce = torch.zeros(Silian_bsz, self.n_routed_experts, device=hidden_states.device)
                Silian_ce.scatter_add_(1, Silian_topk_idx_for_aux_loss,
                                torch.ones(Silian_bsz, Silian_seq_len * Silian_aux_topk, device=hidden_states.device)).div_(
                    Silian_seq_len * Silian_aux_topk / self.n_routed_experts)
                Silian_aux_loss = (Silian_ce * Silian_scores_for_seq_aux.mean(dim=1)).sum(dim=1).mean() * self.alpha
            else:
                Silian_mask_ce = F.one_hot(Silian_topk_idx_for_aux_loss.view(-1), num_classes=self.n_routed_experts)
                Silian_ce = Silian_mask_ce.float().mean(0)
                Silian_Pi = Silian_scores_for_aux.mean(0)
                Silian_fi = Silian_ce * self.n_routed_experts
                Silian_aux_loss = (Silian_Pi * Silian_fi).sum() * self.alpha
        else:
            Silian_aux_loss = None
        return Silian_topk_idx, Silian_topk_weight, Silian_aux_loss


class MoEBlock(nn.Module):
    def __init__(Silian_self, Silian_dim, Silian_num_experts=8, Silian_moe_top_k=2,
                 Silian_activation_fn="gelu", Silian_dropout=0.0, Silian_final_dropout=False,
                 Silian_ff_inner_dim=None, Silian_ff_bias=True):
        super().__init__()
        Silian_self.moe_top_k = Silian_moe_top_k
        Silian_self.experts = nn.ModuleList([
            FeedForward(Silian_dim, dropout=Silian_dropout, activation_fn=Silian_activation_fn, final_dropout=Silian_final_dropout,
                        inner_dim=Silian_ff_inner_dim, bias=Silian_ff_bias)
            for Silian_i in range(Silian_num_experts)])
        Silian_self.gate = MoEGate(Silian_embed_dim=Silian_dim, Silian_num_experts=Silian_num_experts, Silian_num_experts_per_tok=Silian_moe_top_k)

        Silian_self.shared_experts = FeedForward(Silian_dim, dropout=Silian_dropout, activation_fn=Silian_activation_fn,
                                          final_dropout=Silian_final_dropout, inner_dim=Silian_ff_inner_dim,
                                          bias=Silian_ff_bias)

    def initialize_weight(Silian_self):
        pass

    def forward(Silian_self, hidden_states):
        Silian_identity = hidden_states
        Silian_orig_shape = hidden_states.shape
        Silian_topk_idx, Silian_topk_weight, Silian_aux_loss = Silian_self.gate(hidden_states)

        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        Silian_flat_topk_idx = Silian_topk_idx.view(-1)
        if Silian_self.training:
            hidden_states = hidden_states.repeat_interleave(Silian_self.moe_top_k, dim=0)
            Silian_y = torch.empty_like(hidden_states, dtype=hidden_states.dtype)
            for Silian_i, Silian_expert in enumerate(Silian_self.experts):
                Silian_y[Silian_flat_topk_idx == Silian_i] = Silian_expert(hidden_states[Silian_flat_topk_idx == Silian_i])
            Silian_y = (Silian_y.view(*Silian_topk_weight.shape, -1) * Silian_topk_weight.unsqueeze(-1)).sum(dim=1)
            Silian_y = Silian_y.view(*Silian_orig_shape)
            Silian_y = AddAuxiliaryLoss.apply(Silian_y, Silian_aux_loss)
        else:
            Silian_y = Silian_self.moe_infer(hidden_states, Silian_flat_topk_idx, Silian_topk_weight.view(-1, 1)).view(*Silian_orig_shape)
        Silian_y = Silian_y + Silian_self.shared_experts(Silian_identity)
        return Silian_y

    @torch.no_grad()
    def moe_infer(Silian_self, x, flat_expert_indices, flat_expert_weights):
        Silian_expert_cache = torch.zeros_like(x)
        Silian_idxs = flat_expert_indices.argsort()
        Silian_tokens_per_expert = flat_expert_indices.bincount().cpu().numpy().cumsum(0)
        Silian_token_idxs = Silian_idxs // Silian_self.moe_top_k
        for Silian_i, Silian_end_idx in enumerate(Silian_tokens_per_expert):
            Silian_start_idx = 0 if Silian_i == 0 else Silian_tokens_per_expert[Silian_i - 1]
            if Silian_start_idx == Silian_end_idx:
                continue
            Silian_expert = Silian_self.experts[Silian_i]
            Silian_exp_token_idx = Silian_token_idxs[Silian_start_idx:Silian_end_idx]
            Silian_expert_tokens = x[Silian_exp_token_idx]
            Silian_expert_out = Silian_expert(Silian_expert_tokens)
            Silian_expert_out.mul_(flat_expert_weights[Silian_idxs[Silian_start_idx:Silian_end_idx]])

            # for fp16 and other dtype
            Silian_expert_cache = Silian_expert_cache.to(Silian_expert_out.dtype)
            Silian_expert_cache.scatter_reduce_(0, Silian_exp_token_idx.view(-1, 1).repeat(1, x.shape[-1]), Silian_expert_out, reduce='sum')
        return Silian_expert_cache
