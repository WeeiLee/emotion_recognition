class VideoConfig:
    CSV_PATH = r"D:\Uni\TFG\EMO_DB\face_lmdb\face_lmdb_metadata_final.csv"
    LMDB_PATH = r"D:\Uni\TFG\EMO_DB\face_lmdb"
    OUTPUT_DIR = r"D:\Uni\TFG\CODE\hsemotion_video_lmdb"

    NUM_CLASSES = 7
    CLIP_LEN = 32
    BATCH_SIZE = 8
    EPOCHS = 50
    FEATURE_DIM = 1280
    LR = 5e-5
    BACKBONE_LR = 1e-5
    WEIGHT_DECAY = 1e-4
    DROPOUT = 0.3

    D_MODEL = 256
    NHEAD = 4
    NUM_LAYERS = 2

    FREEZE_BACKBONE = True
    TRAINABLE_BACKBONE_PREFIXES = ["blocks.6", "conv_head", "bn2"]

    USE_DELTA = True
    HSEMOTION_MODEL_NAME = "enet_b0_8_best_afew"

    EARLY_STOP_PATIENCE = 2
    SEED = 42
    NUM_WORKERS = 0