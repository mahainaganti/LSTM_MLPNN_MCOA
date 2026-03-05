import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Flatten
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt

# Load dataset
file_path = r"C:\Users\parka\OneDrive\Documents\mfc_eoc_proj\eee_uid\IEA_EDGAR_1970_2023.csv"
df = pd.read_csv(file_path)

# Extract numeric year columns and keep only relevant data
year_columns = [col for col in df.columns if col.isdigit()]
df = df[['Country', 'Sector'] + year_columns].dropna()

# One-hot encode categorical columns
df = pd.get_dummies(df, columns=['Country', 'Sector'])

# Define latest year and past years for training
latest_year = max(map(int, year_columns))
past_years = [str(year) for year in range(latest_year - 10, latest_year)]

print(f"Available years: {year_columns}")
print(f"Using {latest_year} as target year")

# Define features and target
X = df[past_years + list(df.columns.difference(year_columns))].values
y = df[str(latest_year)].values

# Normalize
scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()
X = scaler_X.fit_transform(X)
y = scaler_y.fit_transform(y.reshape(-1, 1))

# Reshape for LSTM
X = X.reshape((X.shape[0], X.shape[1], 1))

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define hybrid model
def create_hybrid_model(lstm_units=64, mlp_units=32, learning_rate=0.001):
    model = Sequential([
        LSTM(lstm_units, activation='relu', return_sequences=True, input_shape=(X_train.shape[1], 1)),
        LSTM(lstm_units // 2, activation='relu'),
        Flatten(),
        Dense(mlp_units, activation='relu'),
        Dense(mlp_units // 2, activation='relu'),
        Dense(1, activation='linear')
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate), loss='mse', metrics=['mae'])
    return model

# Train model
hybrid_model = create_hybrid_model()
history = hybrid_model.fit(X_train, y_train, epochs=50, batch_size=64, validation_data=(X_test, y_test))

# Plot training history
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title("Model Loss over Epochs")
plt.xlabel("Epochs")
plt.ylabel("Loss (MSE)")
plt.legend()
plt.show()

# Predict and evaluate
y_pred = hybrid_model.predict(X_test)
y_pred_inv = scaler_y.inverse_transform(y_pred)
y_test_inv = scaler_y.inverse_transform(y_test)

mse = mean_squared_error(y_test_inv, y_pred_inv)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test_inv, y_pred_inv)

print(f"\nModel Evaluation on Test Data:")
print(f"➡ Mean Squared Error (MSE): {mse:.2f}")
print(f"➡ Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"➡ Mean Absolute Error (MAE): {mae:.2f}")

# Function to predict CO2 emission
def predict_co2():
    print("\nEnter details for CO2 emission prediction:")
    country = input("Enter 3-letter Country Code (e.g., USA, IND, CHN): ")
    year = int(input(f"Enter Year ({min(map(int, year_columns))}-2030): "))
    sector = input("Enter Sector Name (e.g., Road Transportation, Railways): ")

    # Prepare empty input vector
    input_data = np.zeros((1, X_train.shape[1]))

    # Predict for future year (naively based on trend)
    if year > latest_year:
        recent_values = df[past_years].mean(axis=1)
        trend = recent_values.iloc[-1] - recent_values.iloc[-2]
        future_value = recent_values.iloc[-1] + trend
        input_data[0, -1] = future_value

    # Encode country
    country_col = f'Country_{country}'
    if country_col in df.columns:
        country_idx = list(df.columns.difference(year_columns)).index(country_col)
        input_data[0, len(past_years) + country_idx] = 1
    else:
        print(f"⚠ Warning: Country '{country}' not found in training data.")

    # Encode sector
    sector_col = f'Sector_{sector}'
    if sector_col in df.columns:
        sector_idx = list(df.columns.difference(year_columns)).index(sector_col)
        input_data[0, len(past_years) + sector_idx] = 1
    else:
        print(f"⚠ Warning: Sector '{sector}' not found in training data.")

    # Normalize and reshape
    input_data = scaler_X.transform(input_data)
    input_data = input_data.reshape((1, input_data.shape[1], 1))

    # Predict
    prediction = hybrid_model.predict(input_data)
    predicted_value = scaler_y.inverse_transform(prediction)[0][0]
    print(f"\n🔮 Predicted CO2 Emission for {country} in {year} ({sector}): {predicted_value:.2f} metric tons\n")

# Run the prediction
predict_co2()
