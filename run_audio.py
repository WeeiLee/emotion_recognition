import gc
from common.plot_utils import draw_confusion_matrix
from transformers import Trainer
from training.audio_trainer import ImbalancedTrainer
from configs.audio_config import AudioConfig
from models.audio_model import build_audio_model, get_extractor
from training.audio_trainer_utils import build_training_args, early_stopping_callback
from custom_datasets.audio_dataset import LMDBAudioEmotionDataset
from common.seed import set_seed
from common.csv_data_utils import load_metadata, check_split_leakage, print_distribution, save_predictions
from common.eval_utils import compute_metrics, print_report, get_detailed_result

def main():

    print("Carga de configuración...")
    # cargar la configuración del entrenamiento de audio
    cfg = AudioConfig()
    set_seed(cfg.SEED)

    # construir el modelo de audio y los argumentos de entrenamiento
    model = build_audio_model(cfg)
    training_args = build_training_args(cfg)
   
    print("\nCargando y preparando los datos...")
    # cargar el CSV de metadatos y dividirlo en conjuntos de entrenamiento, validación y prueba
    df = load_metadata(cfg.CSV_PATH)
    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    test_df = df[df["split"] == "test"].copy()

    if len(train_df) == 0 or len(val_df) == 0 or len(test_df) == 0:
        raise ValueError("train / val / test uno de ellos está vacío")

    print_distribution("TRAIN", train_df)
    print_distribution("VAL", val_df)
    print_distribution("TEST", test_df)
    check_split_leakage(train_df, val_df, test_df)

    feature_extractor = get_extractor(cfg.MODEL_NAME)
    
    # crear los datasets de audio para entrenamiento, validación y prueba
    train_dataset = LMDBAudioEmotionDataset(
        train_df,
        cfg.LMDB_PATH,
        feature_extractor,
        is_train=True,
        sample_rate=cfg.SAMPLE_RATE,
        max_length=cfg.MAX_LENGTH,
    )

    val_dataset = LMDBAudioEmotionDataset(
        val_df,
        cfg.LMDB_PATH,
        feature_extractor,
        is_train=False,
        sample_rate=cfg.SAMPLE_RATE,
        max_length=cfg.MAX_LENGTH,
    )

    test_dataset = LMDBAudioEmotionDataset(
        test_df,
        cfg.LMDB_PATH,
        feature_extractor,
        is_train=False,
        sample_rate=cfg.SAMPLE_RATE,
        max_length=cfg.MAX_LENGTH,
    )

    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[early_stopping_callback(cfg)],
    )

    if cfg.USE_IMBALANCED_TRAINER:
        trainer = ImbalancedTrainer(
            **trainer_kwargs,
            class_weights=cfg.CLASS_WEIGHTS,
        )
    else:
        trainer = Trainer(**trainer_kwargs)

    print("\nStart training...")
    trainer.train()

    print("\nFinal TEST evaluation:")

    preds = trainer.predict(test_dataset)
    y_true, y_pred = get_detailed_result(preds)

    # imprimir el informe de clasificación y guardar las predicciones en un CSV    
    print_report(y_true, y_pred)
    save_predictions(test_df, y_true, y_pred, cfg)
    draw_confusion_matrix(y_true, y_pred, cfg)

    # guardar el mejor modelo y el extractor de características
    trainer.save_model(f"{cfg.OUTPUT_DIR}/best_model")
    feature_extractor.save_pretrained(f"{cfg.OUTPUT_DIR}/best_model")
    print("\nSaved model to:", f"{cfg.OUTPUT_DIR}/best_model")
    
    # liberar memoria
    del model
    del trainer
    gc.collect()
    

if __name__ == "__main__":
    print("Iniciando el script de entrenamiento de audio...")
    main()