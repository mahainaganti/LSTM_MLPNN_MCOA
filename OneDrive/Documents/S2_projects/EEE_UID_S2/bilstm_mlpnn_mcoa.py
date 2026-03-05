import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, LSTM, Dropout, Input, Bidirectional
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from pyswarm import pso
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Load and Preprocess Data
file_path = r"C:\Users\parka\OneDrive\Documents\mfc_eoc_proj\eee_uid\IEA_EDGAR_1970_2023.csv"
df = pd.read_csv(file_path)
df = df.fillna(0)

# Select Features & Target
X = df.iloc[:, 2:-1].values
y = df.iloc[:, -1].values

# Normalize Data
scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()
X_scaled = scaler_X.fit_transform(X)
y_scaled = scaler_y.fit_transform(y.reshape(-1, 1))

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_scaled, test_size=0.2, random_state=42)

# Reshape for LSTM
X_train_LSTM = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
X_test_LSTM = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

# Define LSTM Model
input_layer = Input(shape=(X_train_LSTM.shape[1], 1))
lstm_layer = Bidirectional(LSTM(128, return_sequences=True))(input_layer)
lstm_layer = Dropout(0.4)(lstm_layer)
lstm_layer = Bidirectional(LSTM(128, return_sequences=False))(lstm_layer)
lstm_layer = Dropout(0.4)(lstm_layer)
lstm_features = Dense(25, activation='relu')(lstm_layer)
lstm_output = Dense(1)(lstm_features)

lstm_model = Model(inputs=input_layer, outputs=lstm_output)
lstm_model.compile(optimizer='adam', loss='mse')
lstm_model.fit(X_train_LSTM, y_train, epochs=30, batch_size=32, validation_data=(X_test_LSTM, y_test))

# Extract Features
lstm_feature_extractor = Model(inputs=input_layer, outputs=lstm_features)
X_train_features = lstm_feature_extractor.predict(X_train_LSTM)
X_test_features = lstm_feature_extractor.predict(X_test_LSTM)

# Define MLPNN Model
mlpn_model = Sequential([
    Dense(64, input_dim=X_train_features.shape[1], activation='relu'),
    Dense(32, activation='relu'),
    Dense(16, activation='relu'),
    Dense(1, activation='linear')
])
mlpn_model.compile(optimizer='adam', loss='mse')
mlpn_model.fit(X_train_features, y_train, epochs=30, batch_size=32, validation_data=(X_test_features, y_test))

# MCOA Setup
def mcoa(objective, dim, lb, ub, n_packs=5, n_coyotes=5, max_iter=10):
    population = np.random.uniform(lb, ub, (n_packs, n_coyotes, dim))
    scores = np.array([[objective(c) for c in pack] for pack in population])
    leaders = np.argmin(scores, axis=1)

    for iter in range(max_iter):
        for p in range(n_packs):
            for i in range(n_coyotes):
                a, b = np.random.choice(n_coyotes, 2, replace=False)
                alpha = np.random.rand(dim)
                new_coyote = population[p][i] + alpha * (population[p][a] - population[p][b])
                new_coyote = np.clip(new_coyote, lb, ub)
                new_score = objective(new_coyote)

                if new_score < scores[p][i]:
                    population[p][i] = new_coyote
                    scores[p][i] = new_score

        for p in range(n_packs):
            pack_scores = scores[p]
            leaders[p] = np.argmin(pack_scores)

    best_pack = np.argmin([scores[p][leaders[p]] for p in range(n_packs)])
    best_weights = population[best_pack][leaders[best_pack]]
    return best_weights, scores[best_pack][leaders[best_pack]]

# Objective Function
def objective_function(weights):
    weights = np.array(weights).reshape(X_train_features.shape[1], 1)
    X_train_weighted = X_train_features * weights.T
    X_test_weighted = X_test_features * weights.T

    mlpn_model.fit(X_train_weighted, y_train, epochs=5, batch_size=16, verbose=0)
    y_pred = mlpn_model.predict(X_test_weighted)
    mse = np.mean((y_test - y_pred) ** 2)
    return mse

# Run MCOA
dim = X_train_features.shape[1]
lb = np.full(dim, -1.0)
ub = np.full(dim, 1.0)
best_weights, _ = mcoa(objective_function, dim, lb=lb, ub=ub, n_packs=5, n_coyotes=6, max_iter=10)

# Apply best MCOA weights
X_train_best = X_train_features * best_weights
X_test_best = X_test_features * best_weights
mlpn_model.fit(X_train_best, y_train, epochs=30, batch_size=32, validation_data=(X_test_best, y_test))

# --- Evaluation Metrics in normalized units ---
def calculate_rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

# Predictions
y_pred_lstm_mlpn = mlpn_model.predict(X_test_features)
y_pred_final = mlpn_model.predict(X_test_best)

print("\nNormalized Error Metrics")
print("Bidirectional LSTM + MLPNN:")
print(f"  MAE  = {mean_absolute_error(y_test, y_pred_lstm_mlpn):.4f}")
print(f"  MSE  = {mean_squared_error(y_test, y_pred_lstm_mlpn):.4f}")
print(f"  RMSE = {calculate_rmse(y_test, y_pred_lstm_mlpn):.4f}")
print(f"  R²   = {r2_score(y_test, y_pred_lstm_mlpn):.4f}\n")

print("Bidirectional LSTM + MLPNN + MCOA:")
print(f"  MAE  = {mean_absolute_error(y_test, y_pred_final):.4f}")
print(f"  MSE  = {mean_squared_error(y_test, y_pred_final):.4f}")
print(f"  RMSE = {calculate_rmse(y_test, y_pred_final):.4f}")
print(f"  R²   = {r2_score(y_test, y_pred_final):.4f}")