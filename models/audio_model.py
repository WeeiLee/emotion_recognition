from transformers import WavLMForSequenceClassification, AutoFeatureExtractor

# carga el modelo de audio WavLM
def build_audio_model(cfg):
    model = WavLMForSequenceClassification.from_pretrained(
        cfg.MODEL_NAME,
        num_labels=cfg.NUM_LABELS,
        problem_type="single_label_classification",
        use_safetensors=True,
    )

    configure_trainable_parameters(model, cfg)

    return model


# configurar los parámetros de fine tuning del modelo de audio
def configure_trainable_parameters(model, cfg):
    for param in model.wavlm.parameters():
        param.requires_grad = False

    if cfg.FINE_TUNE_WAVLM:
        for name, param in model.wavlm.named_parameters():
            if any(f"encoder.layers.{i}." in name for i in cfg.UNFREEZE_LAYERS):
                param.requires_grad = True

    for param in model.classifier.parameters():
        param.requires_grad = True

    return model

# obtener el extractor de características de audio
def get_extractor(model_name):
    return AutoFeatureExtractor.from_pretrained(model_name)


def load_audio_model(cfg):
    model = WavLMForSequenceClassification.from_pretrained(
        cfg.AUDIO_BEST_MODEL_DIR,
        num_labels=cfg.NUM_LABELS,
        problem_type="single_label_classification",
        use_safetensors=True,
    )

    configure_trainable_parameters(model, cfg)

    return model