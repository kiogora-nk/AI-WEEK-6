# crop_yield_predictor.py
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import joblib

class CropYieldPredictor:
    def __init__(self):
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.feature_columns = [
            'soil_moisture', 'temperature', 'humidity', 'ph_level',
            'nitrogen_content', 'light_intensity', 'rainfall', 'wind_speed'
        ]
    
    def prepare_data(self, sensor_data, historical_yields):
        """Prepare training data from sensor readings and historical yields"""
        X = pd.DataFrame(sensor_data)
        y = pd.Series(historical_yields)
        return X[self.feature_columns], y
    
    def train_model(self, X, y):
        """Train the yield prediction model"""
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
        self.model.fit(X_train, y_train)
        
        # Evaluate model
        train_score = self.model.score(X_train, y_train)
        test_score = self.model.score(X_test, y_test)
        
        return train_score, test_score
    
    def predict_yield(self, current_conditions):
        """Predict crop yield based on current sensor data"""
        prediction = self.model.predict([current_conditions])
        return prediction[0]
    
    def save_model(self, filename='crop_yield_predictor.pkl'):
        """Save trained model for deployment"""
        joblib.dump(self.model, filename)

# Example usage
predictor = CropYieldPredictor()

# Sample training (in practice, use real sensor data)
sample_data = {
    'soil_moisture': [45, 50, 38, 42, 55],
    'temperature': [25, 28, 22, 26, 24],
    'humidity': [60, 65, 58, 62, 59],
    'ph_level': [6.5, 6.8, 6.2, 6.7, 6.4],
    'nitrogen_content': [25, 28, 22, 26, 24],
    'light_intensity': [800, 850, 780, 820, 790],
    'rainfall': [10, 15, 8, 12, 9],
    'wind_speed': [5, 7, 4, 6, 5]
}

historical_yields = [120, 135, 110, 130, 115]  # kg per hectare

X, y = predictor.prepare_data(sample_data, historical_yields)
train_score, test_score = predictor.train_model(X, y)
print(f"Model trained - Train Score: {train_score:.3f}, Test Score: {test_score:.3f}")