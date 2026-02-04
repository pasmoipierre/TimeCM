"""TimeCM: Quad-Modal Multivariate Time Series Forecasting Model."""

import torch
import torch.nn as nn
from typing import List, Optional

from layers.Encoders import TimeSeriesEncoder, VisionEncoder, DualTextEncoder, RevIN
from layers.Alignment import QuadModalFusion


class Model(nn.Module):
    """TimeCM Model for Quad-Modal Time Series Forecasting."""
    
    def __init__(self, configs):
        super(Model, self).__init__()
        
        self.configs = configs
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.label_len = getattr(configs, 'label_len', configs.pred_len // 2)
        self.num_nodes = configs.enc_in
        self.d_model = configs.d_model
        
        self.enable_vision = getattr(configs, 'enable_vision', True)
        self.enable_news = getattr(configs, 'enable_news', True)
        self.enable_prompt = getattr(configs, 'enable_prompt', True)
        
        self.use_revin = getattr(configs, 'use_revin', True)
        if self.use_revin:
            self.revin = RevIN(self.num_nodes, affine=False)
        
        # Encoders
        self.ts_encoder = TimeSeriesEncoder(
            seq_len=configs.seq_len, num_nodes=configs.enc_in, d_model=configs.d_model,
            n_heads=configs.n_heads, e_layers=getattr(configs, 'e_layers', 2),
            dropout=configs.dropout, use_revin=False
        )
        
        self.vision_encoder = VisionEncoder(
            image_size=getattr(configs, 'image_size', 224),
            patch_size=getattr(configs, 'patch_size', 16),
            d_model=configs.d_model, n_heads=configs.n_heads,
            n_layers=getattr(configs, 'vision_layers', 2),
            dropout=configs.dropout, in_channels=3
        )
        
        self.text_encoder = DualTextEncoder(
            d_model=configs.d_model, n_heads=configs.n_heads,
            n_layers=getattr(configs, 'text_layers', 2),
            dropout=configs.dropout,
            use_pretrained=getattr(configs, 'use_pretrained_text', False)
        )
        
        # Fusion
        self.quad_fusion = QuadModalFusion(
            d_model=configs.d_model, n_heads=configs.n_heads,
            n_layers=getattr(configs, 'fusion_layers', 1),
            d_ff=getattr(configs, 'd_ff', configs.d_model * 4),
            dropout=configs.dropout,
            fusion_type=getattr(configs, 'fusion_type', 'gated'),
            res_attention=True
        )
        
        # Decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=configs.d_model, nhead=configs.n_heads,
            dim_feedforward=getattr(configs, 'd_ff', configs.d_model * 4),
            dropout=configs.dropout, batch_first=True, norm_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=getattr(configs, 'd_layers', 2))
        
        # Output projection
        self.output_projection = nn.Sequential(
            nn.Linear(configs.d_model, configs.pred_len),
            nn.Dropout(configs.dropout)
        )
        self.feature_projection = nn.Linear(configs.seq_len, configs.pred_len)
        self.output_gate = nn.Sequential(
            nn.Linear(configs.pred_len * 2, configs.pred_len),
            nn.GELU(),
            nn.Linear(configs.pred_len, 2),
            nn.Softmax(dim=-1)
        )
        self.final_norm = nn.LayerNorm(configs.d_model)
        self._init_weights()
    
    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, x_enc: torch.Tensor, x_mark_enc: torch.Tensor = None,
                x_dec: torch.Tensor = None, x_mark_dec: torch.Tensor = None,
                images: torch.Tensor = None, static_prompts: List[str] = None,
                dynamic_news: List[str] = None, mask: torch.Tensor = None) -> torch.Tensor:
        B, L, N = x_enc.shape
        device = x_enc.device
        
        if self.use_revin:
            x_enc = self.revin(x_enc, 'norm')
        x_enc_original = x_enc
        
        # Encode modalities
        ts_emb = self.ts_encoder(x_enc)
        
        if self.enable_vision and images is not None:
            vision_emb = self.vision_encoder(images)
        else:
            vision_emb = torch.zeros(B, 1, self.d_model, device=device)
        
        if static_prompts is not None and dynamic_news is not None:
            prompt_emb_raw, news_emb_raw = self.text_encoder(static_prompts, dynamic_news, device)
            prompt_emb = prompt_emb_raw if self.enable_prompt else torch.zeros_like(prompt_emb_raw)
            news_emb = news_emb_raw if self.enable_news else torch.zeros_like(news_emb_raw)
        else:
            prompt_emb = torch.zeros(B, 1, self.d_model, device=device)
            news_emb = torch.zeros(B, 1, self.d_model, device=device)
        
        # Fusion and decode
        fused_emb = self.quad_fusion(ts_emb, vision_emb, prompt_emb, news_emb)
        fused_emb = self.final_norm(fused_emb)
        dec_out = self.decoder(fused_emb, fused_emb)
        
        main_pred = self.output_projection(dec_out)
        x_enc_t = x_enc_original.permute(0, 2, 1)
        residual_pred = self.feature_projection(x_enc_t)
        
        combined = torch.cat([main_pred, residual_pred], dim=-1)
        gate_weights = self.output_gate(combined)
        predictions = gate_weights[:, :, 0:1] * main_pred + gate_weights[:, :, 1:2] * residual_pred
        predictions = predictions.permute(0, 2, 1)
        
        if self.use_revin:
            predictions = self.revin(predictions, 'denorm')
        
        return predictions


class ModelConfig:
    """Default configuration for TimeCM model."""
    def __init__(self, **kwargs):
        self.seq_len = kwargs.get('seq_len', 96)
        self.pred_len = kwargs.get('pred_len', 96)
        self.label_len = kwargs.get('label_len', 48)
        self.enc_in = kwargs.get('enc_in', 7)
        self.freq = kwargs.get('freq', 'h')
        self.d_model = kwargs.get('d_model', 64)
        self.n_heads = kwargs.get('n_heads', 8)
        self.e_layers = kwargs.get('e_layers', 2)
        self.d_layers = kwargs.get('d_layers', 2)
        self.d_ff = kwargs.get('d_ff', 256)
        self.dropout = kwargs.get('dropout', 0.1)
        self.image_size = kwargs.get('image_size', 224)
        self.patch_size = kwargs.get('patch_size', 16)
        self.vision_layers = kwargs.get('vision_layers', 2)
        self.text_layers = kwargs.get('text_layers', 2)
        self.use_pretrained_text = kwargs.get('use_pretrained_text', False)
        self.fusion_type = kwargs.get('fusion_type', 'gated')
        self.fusion_layers = kwargs.get('fusion_layers', 1)
        self.use_revin = kwargs.get('use_revin', True)
        self.enable_vision = kwargs.get('enable_vision', True)
        self.enable_news = kwargs.get('enable_news', True)
        self.enable_prompt = kwargs.get('enable_prompt', True)
        for key, value in kwargs.items():
            setattr(self, key, value)
