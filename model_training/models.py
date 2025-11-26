import tensorflow as tf
from tensorflow.keras import layers, models

def build_age_model(input_shape=(128, 128, 3)):
    inputs = layers.Input(shape=input_shape)
    
    # Feature Extraction
    x = layers.Conv2D(32, (3, 3), activation='relu')(inputs)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.BatchNormalization()(x)
    
    x = layers.Conv2D(64, (3, 3), activation='relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.BatchNormalization()(x)
    
    x = layers.Conv2D(128, (3, 3), activation='relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.BatchNormalization()(x)
    
    x = layers.Conv2D(256, (3, 3), activation='relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.BatchNormalization()(x)
    
    x = layers.Flatten()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.4)(x)
    
    # Regression Output (Age)
    outputs = layers.Dense(1, activation='linear', name='age_output')(x)
    
    model = models.Model(inputs=inputs, outputs=outputs, name="Age_Estimator")
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model

def build_gender_model(input_shape=(128, 128, 3)):
    inputs = layers.Input(shape=input_shape)
    
    # Feature Extraction
    x = layers.Conv2D(32, (3, 3), activation='relu')(inputs)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.BatchNormalization()(x)
    
    x = layers.Conv2D(64, (3, 3), activation='relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.BatchNormalization()(x)
    
    x = layers.Conv2D(128, (3, 3), activation='relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.BatchNormalization()(x)
    
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    
    # Classification Output (Gender: 0=Male, 1=Female)
    outputs = layers.Dense(1, activation='sigmoid', name='gender_output')(x)
    
    model = models.Model(inputs=inputs, outputs=outputs, name="Gender_Classifier")
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model
