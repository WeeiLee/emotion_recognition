

import torch
import torch.nn as nn
from hsemotion.facial_emotions import HSEmotionRecognizer

# transformer decoder para procesar secuencias de características de video
class TemporalTransformer(nn.Module):
    def __init__(self, input_dim, d_model=256, nhead=4, num_layers=2, dropout=0.3, max_len=32, use_delta=False):
        super().__init__()
        self.use_delta = use_delta
        real_input_dim = input_dim * 2 if use_delta else input_dim
        self.input_proj = nn.Linear(real_input_dim, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_len, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        if self.use_delta:
            delta = x[:, 1:] - x[:, :-1]
            x = x[:, 1:]
            x = torch.cat([x, delta], dim=-1)
        x = self.input_proj(x)
        x = x + self.pos_embed[:, :x.size(1)]
        x = self.encoder(x)
        x = self.norm(x)
        x = x.mean(dim=1)
        return x

# modelo de reconocimiento de emociones a partir de video
class VideoEmotionModel(nn.Module):
    def __init__(self, backbone, feature_dim, cfg):
        super().__init__()
        self.backbone = backbone
        self.temporal = TemporalTransformer(
            input_dim=feature_dim, d_model=cfg.D_MODEL, nhead=cfg.NHEAD,
            num_layers=cfg.NUM_LAYERS, dropout=cfg.DROPOUT, max_len=cfg.CLIP_LEN, use_delta=cfg.USE_DELTA,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(cfg.DROPOUT),
            nn.Linear(cfg.D_MODEL, cfg.NUM_CLASSES),
        )

    # extraer características de video usando el encoder de video
    def extract_features(self, frames):
        B, T, C, H, W = frames.shape

        frames = frames.view(B * T, C, H, W)
        feats = self.backbone(frames)

        if isinstance(feats, (list, tuple)):
            feats = feats[0]

        feats = feats.view(B, T, -1)

        video_feat = self.temporal(feats)

        return video_feat
    
    def forward(self, frames):
        B, T, C, H, W = frames.shape
        frames = frames.view(B * T, C, H, W)
        feats = self.backbone(frames)
        if isinstance(feats, (list, tuple)):
            feats = feats[0]
        feats = feats.view(B, T, -1)
        video_feat = self.temporal(feats)
        logits = self.classifier(video_feat)
        return logits
    

# construir el modelo de video y devolverlo junto con las transformaciones
def build_video_model(cfg, device):
    fer = HSEmotionRecognizer(
        model_name=cfg.HSEMOTION_MODEL_NAME,
        device=device,
    )

    backbone = fer.model
    backbone.classifier = nn.Identity()

    dummy = torch.zeros(1, 3, fer.img_size, fer.img_size).to(device)
    with torch.no_grad():
        feature_dim = backbone(dummy).shape[1]

    for param in backbone.parameters():
        param.requires_grad = False

    if not cfg.FREEZE_BACKBONE:
        for name, param in backbone.named_parameters():
            if any(name.startswith(prefix) for prefix in cfg.TRAINABLE_BACKBONE_PREFIXES):
                param.requires_grad = True

    model = VideoEmotionModel(
        backbone=backbone,
        feature_dim=feature_dim,
        cfg=cfg,
    )

    return model, fer.test_transforms