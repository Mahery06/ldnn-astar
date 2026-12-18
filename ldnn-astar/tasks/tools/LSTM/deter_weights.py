# deter the appropriate weights of the two elements in modules:value

import os
import tensorflow as tf

_LSTM_DIR = os.path.dirname(os.path.abspath(__file__))
attribute_model = tf.keras.models.load_model(os.path.join(_LSTM_DIR, 'attribute_model.keras'))