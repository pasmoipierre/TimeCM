"""
Cross-Modality Alignment Module for Time-QMA

Inspired by TimeCMA's Cross-Modal Alignment mechanism, this module
performs retrieval-based fusion where:
- Time Series embedding serves as Query
- Vision, Static Prompt, and Dynamic News embeddings serve as Keys/Values

This enables the model to selectively attend to complementary information
from different modalities while treating the time series as the primary signal.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple


class ScaledDotProductAttention(nn.Module):
    """Scaled Dot-Product Attention with optional residual attention"""
    
    def __init__(self, d_model: int, n_heads: int, attn_dropout: float = 0.0, res_attention: bool = False):
        super(ScaledDotProductAttention, self).__init__()
        self.attn_dropout = nn.Dropout(attn_dropout)
        self.res_attention = res_attention
        head_dim = d_model // n_heads
        self.scale = nn.Parameter(torch.tensor(head_dim ** -0.5), requires_grad=False)
    
    def forward(
        self, 
        q: torch.Tensor, 
        k: torch.Tensor, 
        v: torch.Tensor, 
        prev: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            q: Query [B, n_heads, q_len, d_k]
            k: Key [B, n_heads, d_k, kv_len]
            v: Value [B, n_heads, kv_len, d_v]
            prev: Previous attention scores for residual attention
            attn_mask: Attention mask
        
        Returns:
            output: Attention output [B, n_heads, q_len, d_v]
            attn_weights: Attention weights [B, n_heads, q_len, kv_len]
        """
        # Scaled dot-product attention
        attn_scores = torch.matmul(q, k) * self.scale  # [B, n_heads, q_len, kv_len]
        
        # Add previous attention scores (residual attention)
        if prev is not None and self.res_attention:
            attn_scores = attn_scores + prev
        
        # Apply attention mask
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                attn_scores.masked_fill_(attn_mask, float('-inf'))
            else:
                attn_scores = attn_scores + attn_mask
        
        # Softmax normalization
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)
        
        # Apply attention to values
        output = torch.matmul(attn_weights, v)  # [B, n_heads, q_len, d_v]
        
        if self.res_attention:
            return output, attn_weights, attn_scores
        return output, attn_weights


class MultiHeadCrossAttention(nn.Module):
    """
    Multi-Head Cross-Modal Attention
    
    Performs cross-attention where Q comes from one modality (time series)
    and K, V come from another modality (vision/text).
    """
    
    def __init__(
        self, 
        d_model: int, 
        n_heads: int, 
        d_k: int = None, 
        d_v: int = None,
        attn_dropout: float = 0.0, 
        proj_dropout: float = 0.0,
        res_attention: bool = False
    ):
        super(MultiHeadCrossAttention, self).__init__()
        
        d_k = d_model // n_heads if d_k is None else d_k
        d_v = d_model // n_heads if d_v is None else d_v
        
        self.n_heads = n_heads
        self.d_k = d_k
        self.d_v = d_v
        self.res_attention = res_attention
        
        # Linear projections
        self.W_Q = nn.Linear(d_model, d_k * n_heads, bias=True)
        self.W_K = nn.Linear(d_model, d_k * n_heads, bias=True)
        self.W_V = nn.Linear(d_model, d_v * n_heads, bias=True)
        
        # Scaled dot-product attention
        self.attention = ScaledDotProductAttention(d_model, n_heads, attn_dropout, res_attention)
        
        # Output projection
        self.out_proj = nn.Sequential(
            nn.Linear(n_heads * d_v, d_model),
            nn.Dropout(proj_dropout)
        )
    
    def forward(
        self, 
        Q: torch.Tensor, 
        K: torch.Tensor, 
        V: torch.Tensor,
        prev: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            Q: Query from time series [B, q_len, d_model]
            K: Key from other modality [B, kv_len, d_model]
            V: Value from other modality [B, kv_len, d_model]
            prev: Previous attention scores
            attn_mask: Attention mask
        
        Returns:
            output: Cross-attention output [B, q_len, d_model]
            attn_weights: Attention weights
        """
        B = Q.size(0)
        
        # Linear projections and reshape for multi-head
        q = self.W_Q(Q).view(B, -1, self.n_heads, self.d_k).transpose(1, 2)  # [B, n_heads, q_len, d_k]
        k = self.W_K(K).view(B, -1, self.n_heads, self.d_k).permute(0, 2, 3, 1)  # [B, n_heads, d_k, kv_len]
        v = self.W_V(V).view(B, -1, self.n_heads, self.d_v).transpose(1, 2)  # [B, n_heads, kv_len, d_v]
        
        # Apply scaled dot-product attention
        if self.res_attention:
            output, attn_weights, attn_scores = self.attention(q, k, v, prev, attn_mask)
        else:
            output, attn_weights = self.attention(q, k, v, prev, attn_mask)
        
        # Reshape and project output
        output = output.transpose(1, 2).contiguous().view(B, -1, self.n_heads * self.d_v)
        output = self.out_proj(output)
        
        if self.res_attention:
            return output, attn_weights, attn_scores
        return output, attn_weights


class CrossModalAlignmentLayer(nn.Module):
    """
    Single layer of Cross-Modal Alignment (from TimeCMA).
    
    Performs:
    1. Cross-attention between query and key/value
    2. Add & Norm
    3. Feed-forward network
    4. Add & Norm
    """
    
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int = None,
        dropout: float = 0.1,
        attn_dropout: float = 0.0,
        activation: str = 'gelu',
        res_attention: bool = False,
        pre_norm: bool = True
    ):
        super(CrossModalAlignmentLayer, self).__init__()
        
        d_ff = d_ff if d_ff is not None else d_model * 4
        
        self.res_attention = res_attention
        self.pre_norm = pre_norm
        
        # Cross-attention
        self.cross_attn = MultiHeadCrossAttention(
            d_model=d_model,
            n_heads=n_heads,
            attn_dropout=attn_dropout,
            proj_dropout=dropout,
            res_attention=res_attention
        )
        
        # Normalization layers
        self.norm_attn = nn.LayerNorm(d_model)
        self.norm_ff = nn.LayerNorm(d_model)
        
        # Feed-forward network
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU() if activation == 'gelu' else nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )
        
        self.dropout_attn = nn.Dropout(dropout)
        self.dropout_ff = nn.Dropout(dropout)
    
    def forward(
        self, 
        q: torch.Tensor, 
        k: torch.Tensor, 
        v: torch.Tensor,
        prev: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            q: Query [B, q_len, d_model]
            k: Key [B, kv_len, d_model]
            v: Value [B, kv_len, d_model]
        
        Returns:
            output: Aligned output [B, q_len, d_model]
        """
        # Pre-norm
        if self.pre_norm:
            q_norm = self.norm_attn(q)
            k_norm = self.norm_attn(k)
            v_norm = self.norm_attn(v)
        else:
            q_norm, k_norm, v_norm = q, k, v
        
        # Cross-attention
        if self.res_attention:
            attn_out, attn_weights, scores = self.cross_attn(q_norm, k_norm, v_norm, prev, attn_mask)
        else:
            attn_out, attn_weights = self.cross_attn(q_norm, k_norm, v_norm, prev, attn_mask)
        
        # Add & Norm
        q = q + self.dropout_attn(attn_out)
        if not self.pre_norm:
            q = self.norm_attn(q)
        
        # Feed-forward
        if self.pre_norm:
            q_norm = self.norm_ff(q)
        else:
            q_norm = q
        
        ff_out = self.ff(q_norm)
        q = q + self.dropout_ff(ff_out)
        
        if not self.pre_norm:
            q = self.norm_ff(q)
        
        if self.res_attention:
            return q, scores
        return q


class CrossModalAlignment(nn.Module):
    """
    Cross-Modal Alignment Module (inspired by TimeCMA).
    
    Aligns time series embeddings with a single modality's embeddings
    using cross-attention mechanism.
    """
    
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_layers: int = 1,
        d_ff: int = None,
        dropout: float = 0.1,
        attn_dropout: float = 0.0,
        activation: str = 'gelu',
        res_attention: bool = True,
        pre_norm: bool = True
    ):
        super(CrossModalAlignment, self).__init__()
        
        self.res_attention = res_attention
        
        self.layers = nn.ModuleList([
            CrossModalAlignmentLayer(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                dropout=dropout,
                attn_dropout=attn_dropout,
                activation=activation,
                res_attention=res_attention,
                pre_norm=pre_norm
            ) for _ in range(n_layers)
        ])
    
    def forward(
        self, 
        q: torch.Tensor, 
        k: torch.Tensor, 
        v: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            q: Query (time series) [B, q_len, d_model]
            k: Key (other modality) [B, kv_len, d_model]
            v: Value (other modality) [B, kv_len, d_model]
        
        Returns:
            output: Aligned output [B, q_len, d_model]
        """
        scores = None
        
        for layer in self.layers:
            if self.res_attention:
                q, scores = layer(q, k, v, prev=scores)
            else:
                q = layer(q, k, v)
        
        return q


class QuadModalFusion(nn.Module):
    """
    Quad-Modal Fusion Module for Time-QMA.
    
    Performs cross-modal alignment between time series and three other modalities:
    1. Vision (image representations)
    2. Static Prompt (domain descriptions)
    3. Dynamic News (time-aligned news/reports)
    
    Uses the time series as Query and other modalities as Keys/Values,
    then fuses the aligned representations.
    """
    
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_layers: int = 1,
        d_ff: int = None,
        dropout: float = 0.1,
        fusion_type: str = 'gated',  # 'gated', 'concat', 'add'
        res_attention: bool = True
    ):
        super(QuadModalFusion, self).__init__()
        
        self.d_model = d_model
        self.fusion_type = fusion_type
        
        # Cross-modal alignment for each modality
        self.ts_vision_align = CrossModalAlignment(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            dropout=dropout,
            res_attention=res_attention
        )
        
        self.ts_prompt_align = CrossModalAlignment(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            dropout=dropout,
            res_attention=res_attention
        )
        
        self.ts_news_align = CrossModalAlignment(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            dropout=dropout,
            res_attention=res_attention
        )
        
        # Fusion mechanism
        if fusion_type == 'gated':
            # Learnable gating mechanism
            self.fusion_gate = nn.Sequential(
                nn.Linear(d_model * 4, d_model * 2),
                nn.GELU(),
                nn.Linear(d_model * 2, 4),
                nn.Softmax(dim=-1)
            )
            self.fusion_proj = nn.Linear(d_model, d_model)
        elif fusion_type == 'concat':
            self.fusion_proj = nn.Linear(d_model * 4, d_model)
        else:  # 'add'
            self.fusion_proj = nn.Linear(d_model, d_model)
        
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        ts_emb: torch.Tensor,
        vision_emb: torch.Tensor,
        prompt_emb: torch.Tensor,
        news_emb: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            ts_emb: Time series embedding [B, ts_len, d_model]
            vision_emb: Vision embedding [B, vision_len, d_model]
            prompt_emb: Static prompt embedding [B, prompt_len, d_model]
            news_emb: Dynamic news embedding [B, news_len, d_model]
        
        Returns:
            fused_emb: Fused quad-modal embedding [B, ts_len, d_model]
        """
        B, ts_len, _ = ts_emb.shape
        
        # Cross-modal alignment: TS as Query, others as Key/Value
        ts_vision = self.ts_vision_align(ts_emb, vision_emb, vision_emb)  # [B, ts_len, d_model]
        ts_prompt = self.ts_prompt_align(ts_emb, prompt_emb, prompt_emb)  # [B, ts_len, d_model]
        ts_news = self.ts_news_align(ts_emb, news_emb, news_emb)  # [B, ts_len, d_model]
        
        # Fusion
        if self.fusion_type == 'gated':
            # Concatenate all aligned embeddings for gating
            concat_emb = torch.cat([ts_emb, ts_vision, ts_prompt, ts_news], dim=-1)  # [B, ts_len, d_model*4]
            
            # Compute gating weights
            gate_weights = self.fusion_gate(concat_emb)  # [B, ts_len, 4]
            
            # Weighted combination
            fused_emb = (
                gate_weights[:, :, 0:1] * ts_emb +
                gate_weights[:, :, 1:2] * ts_vision +
                gate_weights[:, :, 2:3] * ts_prompt +
                gate_weights[:, :, 3:4] * ts_news
            )  # [B, ts_len, d_model]
            
            fused_emb = self.fusion_proj(fused_emb)
            
        elif self.fusion_type == 'concat':
            concat_emb = torch.cat([ts_emb, ts_vision, ts_prompt, ts_news], dim=-1)
            fused_emb = self.fusion_proj(concat_emb)
            
        else:  # 'add'
            fused_emb = ts_emb + ts_vision + ts_prompt + ts_news
            fused_emb = self.fusion_proj(fused_emb)
        
        # Residual connection and normalization
        fused_emb = self.layer_norm(fused_emb + ts_emb)
        fused_emb = self.dropout(fused_emb)
        
        return fused_emb

