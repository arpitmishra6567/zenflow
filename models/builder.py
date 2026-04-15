import tensorflow as tf
from utils.helpers import load_config

def build_model(config):
    img_size = config['data']['img_size']
    num_classes = config['data']['num_classes']
    
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(img_size, img_size, 3),
        include_top=False,
        weights=config['model']['weights']
    )
    
    # Freeze the backbone
    base_model.trainable = False

    model = tf.keras.Sequential([
        base_model,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dropout(config['model']['dropout_rate']),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config['model']['learning_rate']),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model