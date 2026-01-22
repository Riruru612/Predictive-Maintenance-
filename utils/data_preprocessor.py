"""
Data preprocessing module that matches the training notebooks exactly
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import pickle
import os

class DataPreprocessor:
    def __init__(self):
        self.scaler = None
        self.feature_cols = None
        self.window_size = 30  
        
    def load_scaler(self, scaler_path):
        """Load the scaler used in training"""
        try:
            with open(scaler_path, 'rb') as f:
                scaler_data = pickle.load(f)
                self.scaler = scaler_data['scaler']
                self.feature_cols = scaler_data['feature_cols']
            print(f"Loaded scaler with {len(self.feature_cols)} features")
            return True
        except Exception as e:
            print(f"Error loading scaler: {e}")
            return False
    
    def prepare_lstm_sequence(self, machine_data):
        """
        Prepare LSTM sequence exactly as in training notebook
        Uses last 30 cycles or pads if shorter
        """
        if self.scaler is None or self.feature_cols is None:
            raise ValueError("Scaler not loaded. Call load_scaler() first.")
        
        
        feature_data = machine_data[self.feature_cols].values
        
        
        feature_data_scaled = self.scaler.transform(feature_data)
        
        
        n_cycles = len(feature_data_scaled)
        
        if n_cycles >= self.window_size:
            
            sequence = feature_data_scaled[-self.window_size:]
        else:
            
            pad_size = self.window_size - n_cycles
            padding = np.zeros((pad_size, feature_data_scaled.shape[1]))
            sequence = np.vstack([padding, feature_data_scaled])
        
        
        sequence = sequence.reshape(1, self.window_size, -1)
        
        return sequence
    
    def prepare_xgboost_features(self, machine_data):
        """
        Prepare XGBoost features exactly as in training notebook
        Uses latest reading with proper scaling
        """
        if self.scaler is None or self.feature_cols is None:
            raise ValueError("Scaler not loaded. Call load_scaler() first.")
        
        
        missing_cols = [c for c in self.feature_cols if c not in machine_data.columns]
        if missing_cols:
            print(f"Missing feature columns in machine data: {missing_cols}")
            
            for col in missing_cols:
                machine_data[col] = 0
        
        
        latest_data = machine_data[self.feature_cols].iloc[-1:].values
        
        
        scaled_data = self.scaler.transform(latest_data)
        
        print(f"Features before scaling: {latest_data}")
        print(f"Features after scaling: {scaled_data}")
        
        return scaled_data
    
    def create_training_scaler(self, train_data_path, save_path):
        """
        Create and save scaler from training data (for reference)
        This matches the training notebook exactly
        """
        
        train = pd.read_csv(train_data_path, sep=" ", header=None)
        train = train.dropna(axis=1, how="all")
        
        
        col_names = ["unit", "cycle"] + [f"op{i}" for i in range(1, 4)] + [f"s{i}" for i in range(1, 22)]
        train.columns = col_names
        
        
        feature_cols = [c for c in train.columns if c.startswith("op") or c.startswith("s")]
        
        
        scaler = StandardScaler()
        scaler.fit(train[feature_cols])
        
        
        scaler_data = {
            'scaler': scaler,
            'feature_cols': feature_cols
        }
        
        with open(save_path, 'wb') as f:
            pickle.dump(scaler_data, f)
        
        print(f"Created and saved scaler with {len(feature_cols)} features")
        return scaler, feature_cols

def create_scaler_from_training():
    """Create scaler from training data to match training notebook"""
    preprocessor = DataPreprocessor()
    scaler, feature_cols = preprocessor.create_training_scaler(
        'Dataset/train_FD001.txt', 
        'models/training_scaler.pkl'
    )
    return scaler, feature_cols

