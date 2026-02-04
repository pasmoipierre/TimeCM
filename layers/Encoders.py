"""
Time-QMA Encoders

This module contains the four encoders for the quad-modal framework:
1. TimeSeriesEncoder (TSE) - Ported from TimeCMA
2. VisionEncoder (VAL) - Ported from Time-VLM
3. TextEncoder - For static prompts and dynamic news (using frozen LLM)

Each encoder produces embeddings in a unified d_model dimension for cross-modal alignment.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, List

try:
    from transformers import AutoModel, AutoTokenizer, CLIPVisionModel, CLIPImageProcessor
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False
    print("Warning: transformers not installed. CLIP and BERT will not be available.")


# ============================================
# Positional Encoding Components
# ============================================

class PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding"""
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model).float()
        pe.require_grad = False
        
        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        return self.pe[:, :x.size(1)]


class TokenEmbedding(nn.Module):
    """1D Convolutional token embedding"""
    def __init__(self, c_in, d_model):
        super(TokenEmbedding, self).__init__()
        padding = 1 if torch.__version__ >= '1.5.0' else 2
        self.tokenConv = nn.Conv1d(
            in_channels=c_in, 
            out_channels=d_model,
            kernel_size=3, 
            padding=padding, 
            padding_mode='circular', 
            bias=False
        )
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')
    
    def forward(self, x):
        x = self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)
        return x


class PatchEmbedding(nn.Module):
    """Patch-based embedding for time series (from Time-VLM)"""
    def __init__(self, d_model, patch_len, stride, padding=0, dropout=0.1):
        super(PatchEmbedding, self).__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.padding_patch_layer = nn.ReplicationPad1d((0, padding))
        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)
        self.position_embedding = PositionalEncoding(d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        # x: [B, n_vars, seq_len]
        n_vars = x.shape[1]
        x = self.padding_patch_layer(x)
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        x = torch.reshape(x, (x.shape[0] * x.shape[1], x.shape[2], x.shape[3]))
        x = self.value_embedding(x) + self.position_embedding(x)
        return self.dropout(x), n_vars


# ============================================
# Normalization
# ============================================

class RevIN(nn.Module):
    """Reversible Instance Normalization (from TimeCMA)"""
    def __init__(self, num_features: int, eps=1e-5, affine=False):
        super(RevIN, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))
    
    def forward(self, x, mode: str):
        if mode == 'norm':
            self._get_statistics(x)
            x = self._normalize(x)
        elif mode == 'denorm':
            x = self._denormalize(x)
        return x
    
    def _get_statistics(self, x):
        dim2reduce = tuple(range(1, x.ndim - 1))
        self.mean = torch.mean(x, dim=dim2reduce, keepdim=True).detach()
        self.stdev = torch.sqrt(torch.var(x, dim=dim2reduce, keepdim=True, unbiased=False) + self.eps).detach()
    
    def _normalize(self, x):
        x = x - self.mean
        x = x / self.stdev
        if self.affine:
            x = x * self.affine_weight
            x = x + self.affine_bias
        return x
    
    def _denormalize(self, x):
        if self.affine:
            x = x - self.affine_bias
            x = x / (self.affine_weight + self.eps * self.eps)
        x = x * self.stdev
        x = x + self.mean
        return x


# ============================================
# Time Series Encoder (TSE) - From TimeCMA
# ============================================

class TimeSeriesEncoder(nn.Module):
    """
    Time Series Encoder (TSE) ported from TimeCMA.
    
    Encodes multivariate time series into a representation suitable
    for cross-modal alignment.
    """
    def __init__(
        self,
        seq_len: int,
        num_nodes: int,
        d_model: int = 64,
        n_heads: int = 8,
        e_layers: int = 2,
        dropout: float = 0.1,
        use_revin: bool = True
    ):
        super(TimeSeriesEncoder, self).__init__()
        
        self.seq_len = seq_len
        self.num_nodes = num_nodes
        self.d_model = d_model
        
        # RevIN normalization
        self.use_revin = use_revin
        if use_revin:
            self.normalize_layers = RevIN(num_nodes, affine=False)
        
        # Embedding: Project sequence length to channel dimension
        self.length_to_feature = nn.Linear(seq_len, d_model)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            batch_first=True,
            norm_first=True,
            dropout=dropout
        )
        self.ts_encoder = nn.TransformerEncoder(encoder_layer, num_layers=e_layers)
        
        # Output projection to unified dimension
        self.output_proj = nn.Linear(d_model, d_model)
        self.layer_norm = nn.LayerNorm(d_model)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Time series input [B, seq_len, num_nodes]
        
        Returns:
            enc_out: Encoded representation [B, num_nodes, d_model]
        """
        x = x.float()
        
        # RevIN normalization
        if self.use_revin:
            x = self.normalize_layers(x, 'norm')
        
        # Transpose: [B, seq_len, num_nodes] -> [B, num_nodes, seq_len]
        x = x.permute(0, 2, 1)
        
        # Project sequence to feature dimension: [B, num_nodes, d_model]
        x = self.length_to_feature(x)
        
        # Transformer encoding
        enc_out = self.ts_encoder(x)  # [B, num_nodes, d_model]
        
        # Output projection with residual
        enc_out = self.layer_norm(self.output_proj(enc_out) + x)
        
        return enc_out
    
    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        """Denormalize output if RevIN was used"""
        if self.use_revin:
            x = self.normalize_layers(x, 'denorm')
        return x


# ============================================
# Vision Encoder (VAL) - From Time-VLM
# ============================================

class VisionEncoder(nn.Module):
    """
    Vision Encoder (VAL) - SOTA: CLIP-ViT-Base-Patch32
    
    Loads pretrained CLIP model (openai/clip-vit-base-patch32).
    Output dimension: 768 (frozen CLIP backbone).
    Includes optional projection to custom d_model if needed.
    """
    def __init__(
        self,
        image_size: int = 224,
        patch_size: int = 16,
        d_model: int = 768,
        n_heads: int = 8,
        n_layers: int = 2,
        dropout: float = 0.1,
        in_channels: int = 3,
        use_pretrained: bool = True
    ):
        super(VisionEncoder, self).__init__()
        
        self.image_size = image_size
        self.patch_size = patch_size
        self.d_model = d_model
        self.use_pretrained = use_pretrained
        
        CLIP_MODEL = 'openai/clip-vit-base-patch32'
        
        if use_pretrained and HAS_TRANSFORMERS:
            try:
                print(f"--> LOADING VISION BACKBONE: {CLIP_MODEL}")
                self.clip_model = CLIPVisionModel.from_pretrained(CLIP_MODEL)
                self.clip_processor = CLIPImageProcessor.from_pretrained(CLIP_MODEL)
                
                # Freeze all CLIP weights to preserve pretrained knowledge
                for param in self.clip_model.parameters():
                    param.requires_grad = False
                
                clip_hidden_size = self.clip_model.config.hidden_size  # 768
                
                # Projection layer if d_model != 768
                if d_model != clip_hidden_size:
                    self.proj = nn.Linear(clip_hidden_size, d_model)
                else:
                    self.proj = None
                
                self.backbone_name = CLIP_MODEL
                print(f"--> LOADED VISION BACKBONE: {CLIP_MODEL} (hidden_size={clip_hidden_size})")
                
            except Exception as e:
                print(f"Warning: Failed to load CLIP: {e}")
                print("Falling back to lightweight ViT...")
                self.use_pretrained = False
        
        if not self.use_pretrained or not HAS_TRANSFORMERS:
            # Fallback: Custom lightweight ViT
            print(f"--> FALLBACK VISION BACKBONE: Custom lightweight ViT")
            
            self.num_patches = (image_size // patch_size) ** 2
            
            # Patch embedding using Conv2d
            self.patch_embed = nn.Conv2d(
                in_channels=in_channels,
                out_channels=d_model,
                kernel_size=patch_size,
                stride=patch_size
            )
            
            # Learnable CLS token
            self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
            
            # Position embedding
            self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, d_model))
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
            nn.init.trunc_normal_(self.cls_token, std=0.02)
            
            # Transformer encoder
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * 4,
                dropout=dropout,
                batch_first=True
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
            
            self.proj = None
        
        # Output projection (always present)
        self.output_proj = nn.Linear(d_model, d_model)
        self.layer_norm = nn.LayerNorm(d_model)
    
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Args:
            images: Image tensor [B, 3, H, W]
        
        Returns:
            vision_emb: Vision embedding [B, 1, d_model] or [B, seq_len, d_model]
        """
        B = images.shape[0]
        device = images.device
        
        # Normalize images if they're uint8
        if images.dtype == torch.uint8:
            images = images.float() / 255.0
        elif images.max() > 1.0:
            images = images.float() / 255.0
        
        if self.use_pretrained and HAS_TRANSFORMERS and hasattr(self, 'clip_model'):
            # Use CLIP
            # Resize to 224x224 if needed
            if images.shape[-1] != 224 or images.shape[-2] != 224:
                images = F.interpolate(images, size=(224, 224), mode='bilinear', align_corners=False)
            
            # CLIP normalization
            mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1).to(device)
            std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1).to(device)
            images_normalized = (images - mean) / std
            
            with torch.no_grad():
                outputs = self.clip_model(pixel_values=images_normalized)
                # pooler_output: [B, 768]
                clip_emb = outputs.pooler_output
            
            # Project if needed
            if self.proj is not None:
                x = self.proj(clip_emb)  # [B, d_model]
            else:
                x = clip_emb  # [B, d_model]
            
            x = x.unsqueeze(1)  # [B, 1, d_model]
        else:
            # Fallback: Custom ViT
            x = self.patch_embed(images)  # [B, d_model, H/P, W/P]
            x = x.flatten(2).transpose(1, 2)  # [B, num_patches, d_model]
            
            cls_tokens = self.cls_token.expand(B, -1, -1)
            x = torch.cat([cls_tokens, x], dim=1)  # [B, num_patches+1, d_model]
            x = x + self.pos_embed
            
            x = self.transformer(x)  # [B, num_patches+1, d_model]
            x = x[:, 0:1, :]  # [B, 1, d_model]
        
        # Output projection
        x = self.layer_norm(self.output_proj(x))
        
        return x


# ============================================
# Text Encoder - For Static Prompts & Dynamic News
# ============================================

class TextEncoder(nn.Module):
    """
    Text Encoder - SOTA: BERT
    
    Loads pretrained BERT (google-bert/bert-base-uncased) from Hugging Face.
    Output dimension: 768 (frozen BERT backbone).
    Uses last_hidden_state for sequence-level information (not pooled).
    Includes optional projection to custom d_model if needed.
    Freezes first 6 layers to save memory while preserving output quality.
    """
    def __init__(
        self,
        vocab_size: int = 30522,  # BERT vocab size
        max_seq_len: int = 512,
        d_model: int = 768,
        n_heads: int = 8,
        n_layers: int = 2,
        dropout: float = 0.1,
        use_pretrained: bool = True
    ):
        super(TextEncoder, self).__init__()
        
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.use_pretrained = use_pretrained
        
        BERT_MODEL = 'google-bert/bert-base-uncased'
        
        if use_pretrained and HAS_TRANSFORMERS:
            try:
                print(f"--> LOADING TEXT BACKBONE: {BERT_MODEL}")
                self.tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL)
                self.bert_model = AutoModel.from_pretrained(BERT_MODEL)
                
                bert_hidden_size = self.bert_model.config.hidden_size  # 768
                
                # Freeze first 6 layers to save memory
                num_layers = len(self.bert_model.encoder.layer)
                layers_to_freeze = min(6, num_layers)
                for i in range(layers_to_freeze):
                    for param in self.bert_model.encoder.layer[i].parameters():
                        param.requires_grad = False
                
                # Projection layer if d_model != 768 (keep for flexibility)
                self.proj = nn.Linear(bert_hidden_size, d_model)
                
                self.backbone_name = BERT_MODEL
                print(f"--> LOADED TEXT BACKBONE: {BERT_MODEL} (hidden_size={bert_hidden_size}, frozen_layers={layers_to_freeze})")
                
            except Exception as e:
                print(f"Warning: Failed to load BERT: {e}")
                print("Falling back to lightweight encoder...")
                self.use_pretrained = False
        
        if not self.use_pretrained or not HAS_TRANSFORMERS:
            # Fallback: Simple trainable encoder
            print(f"--> FALLBACK TEXT BACKBONE: Simple Embedding + Transformer")
            
            self.word_embed = nn.Embedding(vocab_size, d_model)
            self.pos_embed = PositionalEncoding(d_model, max_seq_len)
            
            # Transformer encoder
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * 4,
                dropout=dropout,
                batch_first=True
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
            
            self.proj = None
        
        # Output projection (always present)
        self.output_proj = nn.Linear(d_model, d_model)
        self.layer_norm = nn.LayerNorm(d_model)
    
    def _simple_tokenize(self, texts: List[str], device: torch.device) -> torch.Tensor:
        """Simple character-level tokenization for fallback"""
        batch_tokens = []
        for text in texts:
            tokens = [min(ord(c), 30521) for c in text[:self.max_seq_len]]
            tokens = tokens + [0] * (self.max_seq_len - len(tokens))
            batch_tokens.append(tokens[:self.max_seq_len])
        return torch.tensor(batch_tokens, dtype=torch.long, device=device)
    
    def forward(self, texts: List[str], device: torch.device = None) -> torch.Tensor:
        """
        Args:
            texts: List of text strings [B]
            device: Device to place tensors on
        
        Returns:
            text_emb: Text embedding [B, 1, d_model]
        """
        if device is None:
            device = next(self.parameters()).device
        
        if self.use_pretrained and HAS_TRANSFORMERS and hasattr(self, 'bert_model'):
            # Use BERT
            encoding = self.tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_seq_len
            )
            input_ids = encoding['input_ids'].to(device)
            attention_mask = encoding['attention_mask'].to(device)
            
            with torch.no_grad():
                outputs = self.bert_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                # Use last_hidden_state for sequence information, not pooled
                hidden_states = outputs.last_hidden_state  # [B, seq_len, 768]
            
            # Mean pooling with attention mask
            mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
            sum_embeddings = torch.sum(hidden_states * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            bert_emb = sum_embeddings / sum_mask  # [B, 768]
            
            # Project to d_model (even if 768->768, keep for flexibility)
            x = self.proj(bert_emb)  # [B, d_model]
            x = x.unsqueeze(1)  # [B, 1, d_model]
        else:
            # Fallback: Simple encoder
            tokens = self._simple_tokenize(texts, device)
            
            x = self.word_embed(tokens)  # [B, seq_len, d_model]
            x = x + self.pos_embed(x)
            
            x = self.transformer(x)  # [B, seq_len, d_model]
            
            x = x.mean(dim=1, keepdim=True)  # [B, 1, d_model]
        
        # Output projection
        x = self.layer_norm(self.output_proj(x))
        
        return x


class DualTextEncoder(nn.Module):
    """
    Dual Text Encoder - SOTA: BERT Backbone
    
    Uses shared BERT backbone with separate heads for static and dynamic text.
    Supports both SOTA (BERT frozen) and lightweight (trainable) modes.
    """
    def __init__(
        self,
        d_model: int = 768,
        n_heads: int = 8,
        n_layers: int = 2,
        dropout: float = 0.1,
        use_pretrained: bool = True
    ):
        super(DualTextEncoder, self).__init__()
        
        self.d_model = d_model
        
        # Shared text encoder (BERT or fallback)
        self.text_encoder = TextEncoder(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            dropout=dropout,
            use_pretrained=use_pretrained
        )
        
        # Separate projection heads for static and dynamic text
        self.static_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU()
        )
        
        self.dynamic_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU()
        )
    
    def forward(
        self, 
        static_prompts: List[str], 
        dynamic_news: List[str],
        device: torch.device = None
    ) -> tuple:
        """
        Args:
            static_prompts: List of static prompt strings [B]
            dynamic_news: List of dynamic news strings [B]
            device: Device to place tensors on
        
        Returns:
            static_emb: Static prompt embedding [B, 1, d_model]
            dynamic_emb: Dynamic news embedding [B, 1, d_model]
        """
        # Encode static prompts
        static_base = self.text_encoder(static_prompts, device)
        static_emb = self.static_head(static_base)
        
        # Encode dynamic news
        dynamic_base = self.text_encoder(dynamic_news, device)
        dynamic_emb = self.dynamic_head(dynamic_base)
        
        return static_emb, dynamic_emb

