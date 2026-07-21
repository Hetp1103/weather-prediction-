import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler

data = pd.read_csv("weather_timeseries.csv")

scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(data[["temperature"]])

X = []
y = []

for i in range(10, len(scaled_data)):
    X.append(scaled_data[i - 10 : i])
    y.append(scaled_data[i])

X, y = np.array(X), np.array(y)

model = Sequential()
model.add(LSTM(50, input_shape=(X.shape[1], 1)))
model.add(Dense(1))

model.compile(optimizer="adam", loss="mse")
model.fit(X, y, epochs=10, batch_size=16)

model.save("lstm_weather_model.h5")
