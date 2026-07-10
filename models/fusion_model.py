import torch
import torch.nn as nn


class MultimodalFusionModel(nn.Module):
    def __init__(self, audio_encoder, video_encoder, cfg):
        super().__init__()

        self.audio_encoder = audio_encoder
        self.video_encoder = video_encoder

        self.fusion_type = cfg.FUSION_TYPE
        self.ablation_mode = cfg.ABLATION_MODE
        self.use_modality_dropout = cfg.USE_MODALITY_DROPOUT
        self.modality_dropout_p = cfg.MODALITY_DROPOUT_P

        # se entrena solo el clasificador y las proyecciones, cogelando los pesos de los encoders de audio y video
        for p in self.audio_encoder.parameters():
            p.requires_grad = False

        for p in self.video_encoder.parameters():
            p.requires_grad = False

        # audio: WavLM hidden size: 768
        self.audio_proj = nn.Sequential(
            nn.Linear(cfg.AUDIO_FEATURE_DIM, cfg.PROJ_DIM),
            nn.LayerNorm(cfg.PROJ_DIM),
            nn.GELU(),
            nn.Dropout(cfg.FUSION_DROPOUT),
        )

        # video: TemporalTransformer: 256
        self.video_proj = nn.Sequential(
            nn.Linear(cfg.VIDEO_FEATURE_DIM, cfg.PROJ_DIM),
            nn.LayerNorm(cfg.PROJ_DIM),
            nn.GELU(),
            nn.Dropout(cfg.FUSION_DROPOUT),
        )

        if self.ablation_mode == "audio_only":
            classifier_input_dim = cfg.PROJ_DIM

        elif self.ablation_mode == "video_only":
            classifier_input_dim = cfg.PROJ_DIM

        elif self.fusion_type in ["concat", "weighted_concat", "gated"]:
            classifier_input_dim = cfg.PROJ_DIM * 2

        elif self.fusion_type == "weighted_sum":
            classifier_input_dim = cfg.PROJ_DIM

        else:
            raise ValueError(f"Unknown fusion type: {self.fusion_type}")

        self.classifier = nn.Sequential(
            nn.Linear(classifier_input_dim, cfg.FUSION_HIDDEN_DIM),
            nn.GELU(),
            nn.Dropout(cfg.FUSION_DROPOUT),
            nn.Linear(cfg.FUSION_HIDDEN_DIM, cfg.NUM_CLASSES),
        )

        self.gate = nn.Sequential(
            nn.Linear(cfg.PROJ_DIM * 2, cfg.PROJ_DIM * 2),
            nn.Sigmoid(),
        )

        if cfg.AUDIO_WEIGHT <= 0 or cfg.VIDEO_WEIGHT <= 0:
            raise ValueError("AUDIO_WEIGHT and VIDEO_WEIGHT must be positive.")

        self.modality_weight_logits = nn.Parameter(
            torch.log(torch.tensor([
                float(cfg.AUDIO_WEIGHT),
                float(cfg.VIDEO_WEIGHT),
            ])),
            requires_grad=cfg.LEARNABLE_MODALITY_WEIGHTS,
        )

    # para experimento de fusion ponderada
    def get_modality_weights(self):
        return torch.softmax(self.modality_weight_logits, dim=0)
    
    # extraer características de audio usando el encoder de audio
    # aqui se usa mascara de atención para calcular la media ponderada de las características de audio
    def extract_audio_feature(self, input_values, attention_mask=None):
        if attention_mask is not None:
            attention_mask = attention_mask.long()
            empty_mask = attention_mask.sum(dim=1) == 0
            if empty_mask.any():
                attention_mask = attention_mask.clone()
                attention_mask[empty_mask] = 1

        outputs = self.audio_encoder.wavlm(
            input_values,
            attention_mask=attention_mask,
        )
        hidden_states = outputs.last_hidden_state

        if attention_mask is None:
            audio_feat = hidden_states.mean(dim=1)
        else:
            mask_owner = self.audio_encoder
            if not hasattr(mask_owner, "_get_feature_vector_attention_mask"):
                mask_owner = self.audio_encoder.wavlm

            feature_mask = mask_owner._get_feature_vector_attention_mask(
                hidden_states.shape[1],
                attention_mask,
            )
            feature_mask = feature_mask.to(hidden_states.device).unsqueeze(-1)
            feature_mask = feature_mask.to(dtype=hidden_states.dtype)

            denom = feature_mask.sum(dim=1).clamp(min=1.0)
            audio_feat = (hidden_states * feature_mask).sum(dim=1) / denom

        return audio_feat

    # extraer características de video usando el encoder de video
    def extract_video_feature(self, frames):
        video_feat = self.video_encoder.extract_features(frames)
        return video_feat

    # aplicar dropout de modalidad durante el entrenamiento
    def apply_modality_dropout(self, audio_proj, video_proj):
        if (
            not self.training
            or not self.use_modality_dropout
            or self.modality_dropout_p <= 0
            or self.ablation_mode
        ):
            return audio_proj, video_proj

        batch_size = audio_proj.size(0)
        device = audio_proj.device
        keep_audio = (
            torch.rand(batch_size, 1, device=device) > self.modality_dropout_p
        ).to(audio_proj.dtype)
        keep_video = (
            torch.rand(batch_size, 1, device=device) > self.modality_dropout_p
        ).to(video_proj.dtype)

        both_dropped = (keep_audio + keep_video) == 0
        if both_dropped.any():
            restore_audio = (
                torch.rand(batch_size, 1, device=device) > 0.5
            ).to(audio_proj.dtype)
            keep_audio = torch.where(both_dropped, restore_audio, keep_audio)
            keep_video = torch.where(both_dropped, 1.0 - restore_audio, keep_video)

        return audio_proj * keep_audio, video_proj * keep_video

    # dependiendo del tipo de fusion, combinar las características de audio y video y pasar por el clasificador
    def forward(self, input_values, frames, attention_mask=None):
        with torch.no_grad():
            audio_feat = self.extract_audio_feature(input_values, attention_mask)
            video_feat = self.extract_video_feature(frames)

        audio_proj = self.audio_proj(audio_feat)
        video_proj = self.video_proj(video_feat)
        audio_proj, video_proj = self.apply_modality_dropout(audio_proj, video_proj)
        audio_weight, video_weight = self.get_modality_weights()

        if self.ablation_mode == "audio_only":
            fused = audio_proj

        elif self.ablation_mode == "video_only":
            fused = video_proj

        elif self.fusion_type == "concat":
            fused = torch.cat([audio_proj, video_proj], dim=1)

        elif self.fusion_type == "weighted_concat":
            fused = torch.cat([
                audio_weight * audio_proj,
                video_weight * video_proj,
            ], dim=1)

        elif self.fusion_type == "weighted_sum":
            fused = (
                audio_weight * audio_proj
                + video_weight * video_proj
            )

        elif self.fusion_type == "gated":
            concat_feat = torch.cat([audio_proj, video_proj], dim=1)
            gate = self.gate(concat_feat)
            fused = concat_feat * gate

        else:
            raise ValueError(f"Unknown fusion type: {self.fusion_type}")

        logits = self.classifier(fused)

        return logits
