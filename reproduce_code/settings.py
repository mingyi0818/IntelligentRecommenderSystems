"""Protocol constants matching §2–§3 of the ESWA manuscript."""

SEED = 42
TRAIN_FRAC = 0.8
VAL_FRAC = 0.1
# test fold = remainder after train and val

TOP_K = 10
EMBED_DIM = 64
BATCH_SIZE = 2048
LEARNING_RATE = 1e-3
MAX_EPOCHS = 30
EARLY_STOP_PATIENCE = 5
LAMBDA_UI = 0.1
LAMBDA_CV = 0.2
TEMPERATURE = 0.2

# yes=1.0 enters BPR / contrastive training; maybe/no excluded from loss
POSITIVE_LABEL = 1.0
