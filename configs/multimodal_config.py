class MultimodalConfig:
    TRAIN_MODE = "EXCLUDED_EN_BALANCED"

    MODEL_NAME = "microsoft/wavlm-base-plus"
    AUDIO_LMDB_PATH = r"D:\Uni\TFG\EMO_DB\processed_audio\audio_lmdb"
    AUDIO_CSV_PATH = r"D:\Uni\TFG\EMO_DB\processed_audio\metadata_audio_final.csv"
    AUDIO_BEST_MODEL_DIR = r"D:\Uni\TFG\CODE\wavlm_audio_emotion_lmdb\best_model"

    HSEMOTION_MODEL_NAME = "enet_b0_8_best_afew"
    VIDEO_CSV_PATH = r"D:\Uni\TFG\EMO_DB\face_lmdb\face_lmdb_metadata_final.csv"
    VIDEO_LMDB_PATH = r"D:\Uni\TFG\EMO_DB\face_lmdb"
    VIDEO_BEST_CHECKPOINT_PATH = r"D:\best_end2end_freeze_False_delta_True.pt"

    OUTPUT_DIR = "./multimodal/output"

    NUM_LABELS = 7
    NUM_CLASSES = 7
    SEED = 42
    DEVICE = "cuda"

    SAMPLE_RATE = 16000
    MAX_SECONDS = 6
    MAX_LENGTH = SAMPLE_RATE * MAX_SECONDS
    FINE_TUNE_WAVLM = False
    AUDIO_FEATURE_DIM = 768

    VIDEO_FEATURE_DIM = 256
    CLIP_LEN = 32
    USE_DELTA = True
    FREEZE_BACKBONE = True
    D_MODEL = 256
    NHEAD = 4
    NUM_LAYERS = 2
    FEATURE_DIM = 1280
    BACKBONE_LR = 1e-5
    DROPOUT = 0.3

    BATCH_SIZE = 12
    EPOCHS = 50
    LR = 1e-4
    WEIGHT_DECAY = 1e-4
    EARLY_STOP_PATIENCE = 5
    GRAD_CLIP = 5.0

    FUSION_TYPE = "concat"

    PROJ_DIM = 256
    FUSION_HIDDEN_DIM = 256
    FUSION_DROPOUT = 0.3

    AUDIO_WEIGHT = 1.0
    VIDEO_WEIGHT = 1.0
    LEARNABLE_MODALITY_WEIGHTS = False

    USE_MODALITY_DROPOUT = True
    MODALITY_DROPOUT_P = 0.15
    NUM_WORKERS = 0
    ABLATION_MODE = False  # Options: "audio_only", "video_only", False