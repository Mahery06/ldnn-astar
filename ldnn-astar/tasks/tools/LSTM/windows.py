from tensorflow.keras.layers import LSTM,Dense,Input
from tensorflow.keras.models import Sequential
import os

def window_ltsm_model():
    win_model=Sequential([
        Input(shape=(2,4)),
        LSTM(16),
        Dense(1,activation='sigmoid')
    ]
    )

    win_model.load_weights(os.path.join(os.path.dirname(os.path.abspath(__file__)), "win_model.weights.h5"))


    return win_model

win_model=window_ltsm_model()



