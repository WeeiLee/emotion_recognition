
class AudioConfig:

    EMOTION_LABELS = [
    "Neutral", "Angry", "Disgust", "Fear",
    "Happy", "Sad", "Surprise"
    ]

    MODEL_NAME = "microsoft/wavlm-base-plus"

    OUTPUT_DIR = "./wavlm_audio"
    CONFUSION_MATRIX_PATH = "./wavlm_audio/confusion_matrix.png"
    NUM_LABELS = 7

    LMDB_PATH = r"D:\Uni\TFG\EMO_DB\processed_audio\audio_lmdb"
    CSV_PATH = r"D:\Uni\TFG\EMO_DB\processed_audio\metadata_audio_final.csv"

    SAMPLE_RATE = 16000
    MAX_SECONDS = 6
    MAX_LENGTH = SAMPLE_RATE * MAX_SECONDS

    BATCH_SIZE = 16
    EPOCHS = 50

    SEED = 42

    FINE_TUNE_WAVLM = True

    UNFREEZE_LAYERS = ["8","9","10","11"]

    USE_IMBALANCED_TRAINER = True

    CLASS_WEIGHTS = [1.15, 1.0, 1.0, 1.25, 1.0, 1.0, 1.0]

    LEARNING_RATE = 2e-5
    WARMUP_STEPS = 50
    WEIGHT_DECAY = 0.01
    EARLY_STOPPING_PATIENCE = 5
    EARLY_STOPPING_THRESHOLD = 0.001