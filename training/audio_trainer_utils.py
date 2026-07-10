from transformers import TrainingArguments, EarlyStoppingCallback
import torch

# construir los argumentos de entrenamiento para el modelo audio
def build_training_args(cfg):

    return TrainingArguments(

        output_dir=cfg.OUTPUT_DIR,

        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",

        save_total_limit=1,

        learning_rate=cfg.LEARNING_RATE,
        warmup_steps=cfg.WARMUP_STEPS,
        weight_decay=cfg.WEIGHT_DECAY,

        per_device_train_batch_size=cfg.BATCH_SIZE,
        per_device_eval_batch_size=cfg.BATCH_SIZE,

        num_train_epochs=cfg.EPOCHS,

        fp16=torch.cuda.is_available(),

        seed=cfg.SEED,

        load_best_model_at_end=True,

        metric_for_best_model="macro_f1",
        greater_is_better=True,

        dataloader_num_workers=0,

        report_to="none",
    )

def early_stopping_callback(cfg):
    return EarlyStoppingCallback(
        early_stopping_patience=cfg.EARLY_STOPPING_PATIENCE,
        early_stopping_threshold=cfg.EARLY_STOPPING_THRESHOLD,
    )