import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Model, Sequential, load_model
from tensorflow.keras.layers import Dense, LSTM, Dropout, Input, Bidirectional, BatchNormalization, LayerNormalization
from tensorflow.keras.optimizers import AdamW
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping
import random

# Load Data
file_path = r"C:\Users\parka\OneDrive\Documents\mfc_eoc_proj\eee_uid\IEA_EDGAR_1970_2023.csv"
df = pd.read_csv(file_path)
df = df.fillna(0)

# Normalize Data
X_values = df.iloc[:, 2:-1].values
y_values = df.iloc[:, -1].values.reshape(-1, 1)

# Initialize scalers
scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

# Apply scaling
X_scaled = scaler_X.fit_transform(X_values)
y_scaled = scaler_y.fit_transform(y_values)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_scaled, test_size=0.2, random_state=42)

# Reshape for LSTM
X_train_LSTM = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
X_test_LSTM = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

# -------------------------------------
# 🔥 MCOA Integration for Hyperparameter Tuning
# -------------------------------------
def objective_function(params):
    neurons1 = int(params[0])
    neurons2 = int(params[1])
    learning_rate = float(params[2])
    batch_size = int(params[3])

    model = Sequential([  # MLP model inside the objective function
        Dense(neurons1, input_dim=X_train_LSTM.shape[1], activation='elu'),
        Dense(neurons2, activation='elu'),
        Dense(1)
    ])
    optimizer = AdamW(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss='mse')

    model.fit(X_train_LSTM, y_train, epochs=5, batch_size=batch_size, verbose=0)
    y_pred = model.predict(X_test_LSTM)
    
    # Inverse scaling on predictions and true values
    y_pred = scaler_y.inverse_transform(y_pred)  
    y_test_inv = scaler_y.inverse_transform(y_test)  # Proper assignment of y_test_inv
    
    mse = np.mean((y_test_inv - y_pred) ** 2)  # MSE on original scale
    return mse

def mcoa(objective, bounds, n_packs=3, coyotes_per_pack=3, max_iter=2):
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

# ✅ Hyperparameter Bounds for MCOA Optimization
lb = [32, 32, 0.0001, 16]  # Lower bounds: neurons, learning_rate, batch_size
ub = [256, 128, 0.01, 64]  # Upper bounds: neurons, learning_rate, batch_size

# Run MCOA to find the best parameters
best_params, best_loss = mcoa(objective_function, bounds=[lb, ub], max_iter=10 )  # Increased max_iter for better optimization
print(f"✅ Best Hyperparameters (MCOA): {best_params}")

# Extract the best parameters (the list of hyperparameters)
best_neurons1 = int(best_params[0])
best_neurons2 = int(best_params[1])
best_learning_rate = float(best_params[2])
best_batch_size = int(best_params[3])  # 👈 force it to be an integer

# Define the final model using the best hyperparameters found
input_layer = Input(shape=(X_train_LSTM.shape[1], 1))

# BiLSTM Layer
lstm_layer = Bidirectional(LSTM(128, return_sequences=True))(input_layer)
lstm_layer = Dropout(0.4)(lstm_layer)
lstm_layer = LayerNormalization()(lstm_layer)

lstm_layer = Bidirectional(LSTM(128, return_sequences=False))(lstm_layer)
lstm_layer = Dropout(0.4)(lstm_layer)
lstm_layer = LayerNormalization()(lstm_layer)

# Dense Layer after LSTM
lstm_features = Dense(64, activation='elu')(lstm_layer)

# MLPNN Layer (after BiLSTM)
mlpn_layer = Dense(best_neurons1, activation='elu')(lstm_features)
mlpn_layer = BatchNormalization()(mlpn_layer)
mlpn_layer = Dropout(0.4)(mlpn_layer)
mlpn_layer = Dense(best_neurons2, activation='elu')(mlpn_layer)
mlpn_output = Dense(1)(mlpn_layer)

# Final Model
combined_model = Model(inputs=input_layer, outputs=mlpn_output)
combined_model.compile(optimizer=AdamW(learning_rate=best_learning_rate), loss=tf.keras.losses.MeanSquaredError())

# Early Stopping Callback
early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

# Train with the best hyperparameters
combined_model.fit(X_train_LSTM, y_train, epochs=30, batch_size=best_batch_size, validation_data=(X_test_LSTM, y_test), callbacks=[early_stopping])

# Save the final model
combined_model.save('mlpnbilstmmcoa_combined_optimized.h5')
print("✅ Optimized combined model saved as 'mlpnbilstmmcoa_combined_optimized.h5'")

