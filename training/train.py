import os
import tensorflow as tf
from preprocessing.data_loader import get_data_generators
from models.builder import build_model
from utils.helpers import load_config, ensure_dirs

def train():
    config = load_config()
    ensure_dirs(["outputs"])
    
    train_gen, val_gen = get_data_generators()
    model = build_model(config)
    
    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=config['training']['early_stopping_patience'], restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(config['training']['model_save_path'], save_best_only=True),
        tf.keras.callbacks.CSVLogger(config['training']['history_save_path'])
    ]
    
    print("Starting training...")
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=config['training']['epochs'],
        callbacks=callbacks
    )
    print("Training complete. Model saved to", config['training']['model_save_path'])

if __name__ == "__main__":
    train()