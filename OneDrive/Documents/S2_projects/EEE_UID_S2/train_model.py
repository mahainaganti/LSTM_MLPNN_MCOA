import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, LSTM, Dropout, Input, BatchNormalization, LayerNormalization, Bidirectional
from tensorflow.keras.optimizers import AdamW
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import random

# ✅ Load Data
file_path = r"C:\Users\parka\OneDrive\Documents\mfc_eoc_proj\eee_uid\IEA_EDGAR_1970_2023.csv"
df = pd.read_csv(file_path)
df = df.fillna(0)

# ✅ Extract Years
year_columns = df.columns[5:]
available_years = [int(year) for year in year_columns]

# ✅ Normalize Data
X_values = df.iloc[:, 5:-1].values
y_values = df.iloc[:, -1].values.reshape(-1, 1)

scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

X_scaled = scaler_X.fit_transform(X_values)
y_scaled = scaler_y.fit_transform(y_values)

# ✅ Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_scaled, test_size=0.2, random_state=42)

# ✅ Reshape for LSTM
X_train_LSTM = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
X_test_LSTM = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

# 🔹 Define Improved LSTM Model
input_layer = Input(shape=(X_train_LSTM.shape[1], 1))
lstm_layer = Bidirectional(LSTM(128, return_sequences=True))(input_layer)
lstm_layer = Dropout(0.4)(lstm_layer)
lstm_layer = LayerNormalization()(lstm_layer)

lstm_layer = Bidirectional(LSTM(128, return_sequences=False))(lstm_layer)
lstm_layer = Dropout(0.4)(lstm_layer)
lstm_layer = LayerNormalization()(lstm_layer)

lstm_features = Dense(64, activation='elu')(lstm_layer)
lstm_output = Dense(1)(lstm_features)

lstm_model = Model(inputs=input_layer, outputs=lstm_output)
lstm_model.compile(optimizer=AdamW(learning_rate=0.001), loss='mse')

# ✅ Train LSTM Model
lstm_model.fit(X_train_LSTM, y_train, epochs=50, batch_size=32, validation_data=(X_test_LSTM, y_test))
lstm_model.save("lstm_model.h5")

# ✅ Feature Extraction
lstm_feature_extractor = Model(inputs=input_layer, outputs=lstm_features)
X_train_features = lstm_feature_extractor.predict(X_train_LSTM)
X_test_features = lstm_feature_extractor.predict(X_test_LSTM)

# 🔹 Train Base MLPNN (for comparison)
mlpn_model = Sequential([
    Dense(128, input_dim=X_train_features.shape[1], activation='elu'),
    BatchNormalization(),
    Dropout(0.4),
    Dense(64, activation='elu'),
    Dense(32, activation='elu'),
    Dense(1, activation='linear')
])
mlpn_model.compile(optimizer=AdamW(learning_rate=0.001),loss='mse')
mlpn_model.fit(X_train_features, y_train, epochs=50, batch_size=32, validation_data=(X_test_features, y_test))
mlpn_model.save("mlpn_model.h5")

# -------------------------------------
# 🔥 Modified Coyote Optimization Algorithm (MCOA)
# -------------------------------------
def objective_function(params):
    neurons1, neurons2, learning_rate, batch_size = int(params[0]), int(params[1]), params[2], int(params[3])

    model = Sequential([
        Dense(neurons1, input_dim=X_train_features.shape[1], activation='elu'),
        Dense(neurons2, activation='elu'),
        Dense(1, activation='linear')
    ])

    optimizer = AdamW(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss='mse')
    model.fit(X_train_features, y_train, epochs=10, batch_size=batch_size, verbose=0)
    y_pred = model.predict(X_test_features)
    mse = np.mean((y_test - y_pred) ** 2)
    return mse

def mcoa(objective, bounds, n_packs=5, coyotes_per_pack=5, max_iter=10):
    dim = len(bounds[0])
    lower, upper = np.array(bounds[0]), np.array(bounds[1])

    def clip_position(pos):
        return np.clip(pos, lower, upper)

    packs = []
    for _ in range(n_packs):
        pack = []
        for _ in range(coyotes_per_pack):
            position = np.random.uniform(lower, upper)
            fitness = objective(position)
            pack.append({'position': position, 'fitness': fitness})
        packs.append(pack)

    for t in range(max_iter):
        for pack in packs:
            pack.sort(key=lambda x: x['fitness'])
            alpha = pack[0]['position']
            tendency = np.mean([c['position'] for c in pack], axis=0)

            for i in range(coyotes_per_pack):
                coyote = pack[i]
                r1, r2 = random.sample([j for j in range(coyotes_per_pack) if j != i], 2)
                new_pos = coyote['position'] + np.random.rand(dim) * (alpha - pack[r1]['position']) + \
                          np.random.rand(dim) * (tendency - pack[r2]['position'])
                new_pos = clip_position(new_pos)
                new_fitness = objective(new_pos)
                if new_fitness < coyote['fitness']:
                    pack[i] = {'position': new_pos, 'fitness': new_fitness}

    best_coyote = min([c for pack in packs for c in pack], key=lambda x: x['fitness'])
    return best_coyote['position'], best_coyote['fitness']

# ✅ Hyperparameter Bounds
lb = [32, 32, 0.0001, 16]
ub = [256, 128, 0.01, 64]

# ✅ Run MCOA
best_params, best_loss = mcoa(objective_function, bounds=[lb, ub], max_iter=10)

# ✅ Save Results
np.save("best_mcoa_hyperparams.npy", best_params)
print(f"✅ Best Hyperparameters (MCOA): {best_params}")
print("✅ All models trained and MCOA optimization complete.")
