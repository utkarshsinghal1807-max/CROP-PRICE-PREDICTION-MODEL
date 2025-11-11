import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping
import pickle
import os

def load_and_preprocess_data(filepath='data.csv'):
    """Load and preprocess the crop price data."""
    try:
        # Load dataset
        df = pd.read_csv(filepath)
        
        # Convert Date to datetime
        df['Date'] = pd.to_datetime(df['Date'])
        
        # Sort by date ascending
        df = df.sort_values('Date')
        
        # Forward fill missing values
        df['Price'] = df['Price'].fillna(method='ffill') * 10 # Convert from 10kg to per quintal
        
        # Extract price column
        prices = df['Price'].values.reshape(-1, 1)
        
        return prices, df['Date'].values
    except Exception as e:
        raise Exception(f"Error loading data: {str(e)}")

def create_sequences(data, window_size=60, forecast_days=7):
    """Create sequences for LSTM training."""
    X, y = [], []
    
    for i in range(window_size, len(data) - forecast_days + 1):
        X.append(data[i-window_size:i, 0])
        y.append(data[i:i+forecast_days, 0])
    
    return np.array(X), np.array(y)

def train_model():
    """Train the LSTM model for crop price forecasting."""
    print("Starting model training...")
    
    # Load and preprocess data
    prices, dates = load_and_preprocess_data()
    
    # Initialize scaler
    scaler = MinMaxScaler()
    scaled_prices = scaler.fit_transform(prices)
    
    # Create sequences
    X, y = create_sequences(scaled_prices, window_size=60, forecast_days=7)
    
    # Reshape for LSTM (samples, time steps, features)
    X = X.reshape((X.shape[0], X.shape[1], 1))
    
    # Split data (80/20)
    split_index = int(0.8 * len(X))
    X_train, X_test = X[:split_index], X[split_index:]
    y_train, y_test = y[:split_index], y[split_index:]
    
    # Build model architecture
    model = Sequential([
        Input(shape=(60, 1)),
        LSTM(64, return_sequences=True),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(7)  # Output 7 future prices at once
    ])
    
    # Compile model
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    
    # Early stopping
    early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    
    # Train model
    print("Training model...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=30,
        batch_size=16,
        callbacks=[early_stopping],
        verbose=1
    )
    
    # Save model and scaler
    model.save('model.keras')
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    print("Model training completed successfully!")
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Final validation loss: {min(history.history['val_loss']):.4f}")
    
    return model, scaler, history

def main():
    """Main training function."""
    try:
        # Train the model
        model, scaler, history = train_model()
        
        print("\nTraining completed successfully!")
        print("Files created:")
        print("- model.h5 (trained model)")
        print("- scaler.pkl (price scaler)")
        
    except Exception as e:
        print(f"Training failed: {str(e)}")
        raise

if __name__ == "__main__":
    main()