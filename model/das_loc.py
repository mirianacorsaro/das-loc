from dataclasses import dataclass
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertConfig, BertModel
import timm

class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: Optional[int] = None, dropout: float = 0.0):
        super().__init__()
        h = hidden if hidden is not None else max(in_dim, out_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, h),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h, out_dim),
        )

    def forward(self, x): 
        return self.net(x)
    
class LoRALinear(nn.Module):
    """
    Wrap di nn.Linear con LoRA: W x + (alpha/r) * (B @ A) x
    Dove A: (r, in), B: (out, r)
    """
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0, dropout: float = 0.0):
        super().__init__()
        assert isinstance(base, nn.Linear)
        self.base = base
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.r if self.r > 0 else 1.0
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        if self.r > 0:
            self.A = nn.Parameter(torch.zeros(self.r, base.in_features))
            self.B = nn.Parameter(torch.zeros(base.out_features, self.r))
          
            nn.init.kaiming_uniform_(self.A, a=5**0.5)
            nn.init.zeros_(self.B)
        else:
            self.register_parameter("A", None)
            self.register_parameter("B", None)

        for p in self.base.parameters():
            p.requires_grad = False

    def forward(self, x):
        y = self.base(x)
        if self.r > 0:
            x_d = self.lora_dropout(x)
            # (B..., in) -> (B..., r) -> (B..., out)
            lora = F.linear(F.linear(x_d, self.A), self.B) * self.scaling
            y = y + lora
        return y


def apply_lora_to_vit(
    vit: nn.Module,
    r: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.05,
    target=("qkv",),
):
    for p in vit.parameters():
        p.requires_grad = False

    for blk in vit.blocks:
        if hasattr(blk, "attn"):
            attn = blk.attn

            if "qkv" in target and hasattr(attn, "qkv") and isinstance(attn.qkv, nn.Linear):
                attn.qkv = LoRALinear(attn.qkv, r=r, alpha=alpha, dropout=dropout)

            if "proj" in target and hasattr(attn, "proj") and isinstance(attn.proj, nn.Linear):
                attn.proj = LoRALinear(attn.proj, r=r, alpha=alpha, dropout=dropout)

        if "mlp" in target and hasattr(blk, "mlp"):
            mlp = blk.mlp

            if hasattr(mlp, "fc1") and isinstance(mlp.fc1, nn.Linear):
                mlp.fc1 = LoRALinear(mlp.fc1, r=r, alpha=alpha, dropout=dropout)

            if hasattr(mlp, "fc2") and isinstance(mlp.fc2, nn.Linear):
                mlp.fc2 = LoRALinear(mlp.fc2, r=r, alpha=alpha, dropout=dropout)

    return vit

def build_arrivals_tensor(p_arrivals: torch.Tensor, s_arrivals: torch.Tensor) -> torch.Tensor:
    return torch.stack([p_arrivals, s_arrivals], dim=-1)

def attention_mask_from_arrivals(p_arrivals: torch.Tensor, s_arrivals: torch.Tensor) -> torch.Tensor:
    # HF BERT attention_mask: 1 keep, 0 ignore
    return (((p_arrivals >= 0) | (s_arrivals >= 0)).long())

@dataclass
class DASBertCfg:
    bert_hidden: int = 512
    bert_layers: int = 4
    bert_heads: int = 8
    max_position_embeddings: int = 1201

    arr_dim: int = 2
    pos_dim: int = 2

    arr_emb_dim: int = 512
    pos_emb_dim: int = 512

    out_dim: int = 5

    cnn_in_chans: int = 1
    cnn_dim: int = 512

    vit_name: str = "vit_base_patch16_224"
    vit_pretrained: bool = True
    freeze_vit: bool = False

    bert_dropout: float = 0.1

    use_lora: bool = True

def build_bert(cfg):
    return BertModel(BertConfig(
        vocab_size=30522,
        hidden_size=cfg.bert_hidden,
        num_hidden_layers=cfg.bert_layers,
        num_attention_heads=cfg.bert_heads,
        intermediate_size=cfg.bert_hidden * 4,
        max_position_embeddings=cfg.max_position_embeddings,
    ))

class BaseBertOverChannels(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.bert = build_bert(cfg)

        self.cls = nn.Parameter(torch.zeros(1, 1, cfg.bert_hidden))
        nn.init.trunc_normal_(self.cls, std=0.02)

        self.head = SharedEventHead(cfg.bert_hidden, cfg.out_dim)

    def forward_bert(self, tok, attn):
        B = tok.shape[0]

        cls = self.cls.expand(B, -1, -1)
        x = torch.cat([cls, tok], dim=1)

        attn = torch.cat([torch.ones(B,1,device=tok.device), attn, attn], dim=1)

        if x.shape[1] > attn.shape[1]:
            # pad attn_mask if needed
            pad_len = x.shape[1] - attn.shape[1]
            attn = F.pad(attn, (0, pad_len), value=1)

        out = self.bert(inputs_embeds=x, attention_mask=attn)
        pooled = out.last_hidden_state[:, 0]

        return self.head(pooled)
    
class ArrPosBERTLocalizer(BaseBertOverChannels):
    def __init__(self, cfg: DASBertCfg):
        super().__init__(cfg)
        self.arr_proj = MLP(cfg.arr_dim, cfg.arr_emb_dim)
        self.pos_proj = MLP(cfg.pos_dim, cfg.pos_emb_dim)
        self.to_bert = nn.Sequential(
            nn.Linear(cfg.arr_emb_dim, cfg.bert_hidden),
            nn.GELU(),
            nn.Dropout(),
        )

    def forward(self, _, channel_xy, p_arrivals, s_arrivals):
        arr = build_arrivals_tensor(p_arrivals, s_arrivals)  # [B,N,4]
        channel_xy = channel_xy.permute(0, 2, 1).contiguous()
        tok = torch.cat([self.arr_proj(arr), self.pos_proj(channel_xy)], dim=1)
        tok = self.to_bert(tok)  # [B,N,H]
        attn = attention_mask_from_arrivals(p_arrivals, s_arrivals)
        return self.forward_bert(tok, attn)

class SmallCNN1D(nn.Module):
    """
    Input per channel: [B*N, 1, W]
    Output: [B*N, cnn_dim]
    """
    def __init__(self, in_chans: int = 1, cnn_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_chans, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            nn.AdaptiveAvgPool1d(1),  # [B*N,128,1]
        )
        self.proj = nn.Linear(128, cnn_dim)

    def forward(self, x):
        z = self.net(x).squeeze(-1)  # [B*N,128]
        return self.proj(z)          # [B*N,cnn_dim]

class CNNBERTLocalizer(BaseBertOverChannels):
    """
    images: [B,N,W]
    """
    def __init__(self, cfg: DASBertCfg):
        super().__init__(cfg)
        self.cnn = SmallCNN1D(cfg.cnn_in_chans, cfg.cnn_dim)

        self.arr_proj = MLP(cfg.arr_dim, cfg.arr_emb_dim, dropout=cfg.bert_dropout)
        self.pos_proj = MLP(cfg.pos_dim, cfg.pos_emb_dim, dropout=cfg.bert_dropout)

        self.to_bert = nn.Sequential(
            nn.Linear(cfg.cnn_dim, cfg.bert_hidden),
            nn.GELU(),
            nn.Dropout(cfg.bert_dropout),
        )

    def forward(self, images, channel_xy, p_arrivals, s_arrivals):
        B, N, W = images.shape
        x = images.reshape(B * N, 1, W)                 # [B*N,1,W]
        img_emb = self.cnn(x).view(B, N, -1)            # [B,N,cnn_dim]

        arr = build_arrivals_tensor(p_arrivals, s_arrivals)
        channel_xy = channel_xy.permute(0, 2, 1).contiguous()
        tok = torch.cat([self.arr_proj(arr), img_emb, self.pos_proj(channel_xy)], dim=1)
        tok = self.to_bert(tok)

        attn = attention_mask_from_arrivals(p_arrivals, s_arrivals)
        return self.forward_bert(tok, attn)

class LoRALinear(nn.Module):
    def __init__(self, base, r=8, alpha=16, dropout=0.0):
        super().__init__()
        self.base = base
        self.r = r
        self.scaling = alpha / r if r > 0 else 1.0
        self.dropout = nn.Dropout(dropout)

        if r > 0:
            self.A = nn.Parameter(torch.randn(r, base.in_features) * 0.01)
            self.B = nn.Parameter(torch.zeros(base.out_features, r))
        else:
            self.A = None
            self.B = None

        for p in self.base.parameters():
            p.requires_grad = False

    def forward(self, x):
        y = self.base(x)
        if self.r > 0:
            lora = F.linear(F.linear(self.dropout(x), self.A), self.B) * self.scaling
            y = y + lora
        return y

class PatchEmbed1D(nn.Module):
    def __init__(self, in_chans=1, embed_dim=768, patch_size=16):
        super().__init__()
        self.proj = nn.Conv1d(in_chans, embed_dim, patch_size, patch_size)

    def forward(self, x):
        x = self.proj(x)
        return x.transpose(1, 2)

class ViT1D(nn.Module):
    def __init__(self, base_vit, patch_size=16):
        super().__init__()

        self.embed_dim = base_vit.embed_dim
        self.patch_embed = PatchEmbed1D(1, self.embed_dim, patch_size)

        self.blocks = base_vit.blocks
        self.norm = base_vit.norm

        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 7, self.embed_dim))

    def forward(self, x):
        x = self.patch_embed(x)

        B, P, D = x.shape
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)

        if self.pos_embed.shape[1] != x.shape[1]:
            self.pos_embed = nn.Parameter(
                torch.zeros(1, x.shape[1], D, device=x.device)
            )
            nn.init.trunc_normal_(self.pos_embed, std=0.02)

        x = x + self.pos_embed

        for blk in self.blocks:
            x = blk(x)

        x = self.norm(x)
        return x[:, 0]

class CNNFrontEnd(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, 7, padding=3),
            nn.ReLU(),
            nn.Conv1d(32, 64, 5, padding=2),
            nn.ReLU(),
            nn.Conv1d(64, 1, 3, padding=1),
        )

    def forward(self, x):
        return self.net(x)

class SharedEventHead(nn.Module):
    def __init__(self, d_model, out_dim=5):
        super().__init__()
        self.fc = nn.Linear(d_model, out_dim)
        self.unc = nn.Linear(d_model, out_dim)

    def forward(self, x):
        return self.fc(x), self.unc(x)
    
class ViTBERTLocalizer(BaseBertOverChannels):
    def __init__(self, cfg: DASBertCfg):
        super().__init__(cfg)

        base_vit = timm.create_model(
            cfg.vit_name,
            pretrained=cfg.vit_pretrained,
            num_classes=0
        )

        self.vit = ViT1D(base_vit)
        self.frontend = CNNFrontEnd()

        if cfg.use_lora:
            apply_lora_to_vit(self.vit)

        self.arr_proj = MLP(cfg.arr_dim, cfg.arr_emb_dim)
        self.pos_proj = MLP(cfg.pos_dim, cfg.pos_emb_dim)
        self.img_proj = MLP(base_vit.embed_dim, cfg.pos_emb_dim)

        self.to_bert = nn.Linear(
            cfg.arr_emb_dim,
            cfg.bert_hidden
        )

    def forward(self, images, channel_xy, p_arrivals, s_arrivals):
        B, N, W = images.shape

        x = images.reshape(B * N, 1, W)
        x = self.frontend(x)

        feats = []
        for i in range(0, B*N, 64):
            feats.append(self.vit(x[i:i+64]))

        img_emb = torch.cat(feats).view(B, N, -1)

        arr = build_arrivals_tensor(p_arrivals, s_arrivals)
        channel_xy = channel_xy.permute(0, 2, 1)

        tok = torch.cat([
            self.arr_proj(arr),
            self.img_proj(img_emb),
            self.pos_proj(channel_xy)
        ], dim=1)

        tok = self.to_bert(tok)

        attn = attention_mask_from_arrivals(p_arrivals, s_arrivals)

        return self.forward_bert(tok, attn)
    
