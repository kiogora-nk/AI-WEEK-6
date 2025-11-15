# recyclable_classifier.py
import tensorflow as tf
import tensorflow_datasets as tfds
from tensorflow.keras import layers
import numpy as np

class EdgeAIRecyclableClassifier:
    def __init__(self):
        self.model = None
        self.tflite_model = None
        
    def create_model(self):
        """Create a lightweight CNN model for edge deployment"""
        model = tf.keras.Sequential([
            layers.Conv2D(32, (3,3), activation='relu', input_shape=(128, 128, 3)),
            layers.MaxPooling2D(2,2),
            layers.Conv2D(64, (3,3), activation='relu'),
            layers.MaxPooling2D(2,2),
            layers.Conv2D(128, (3,3), activation='relu'),
            layers.GlobalAveragePooling2D(),
            layers.Dense(512, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(6, activation='softmax')  # 6 recyclable categories
        ])
        
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def convert_to_tflite(self):
        """Convert model to TensorFlow Lite format"""
        converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        self.tflite_model = converter.convert()
        
        # Save the TFLite model
        with open('recyclable_classifier.tflite', 'wb') as f:
            f.write(self.tflite_model)
        
        return self.tflite_model
    
    def test_tflite_model(self, test_data):
        """Test the TFLite model with sample data"""
        interpreter = tf.lite.Interpreter(model_content=self.tflite_model)
        interpreter.allocate_tensors()
        
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        # Test with sample data
        results = []
        for sample in test_data:
            interpreter.set_tensor(input_details[0]['index'], sample)
            interpreter.invoke()
            output = interpreter.get_tensor(output_details[0]['index'])
            results.append(output)
        
        return results

# Usage example
if __name__ == "__main__":
    classifier = EdgeAIRecyclableClassifier()
    model = classifier.create_model()
    print("Model created successfully!")
    
    # In practice, you would train the model here
    # model.fit(training_data, training_labels, epochs=10)
    
    tflite_model = classifier.convert_to_tflite()
    print("Model converted to TensorFlow Lite!")