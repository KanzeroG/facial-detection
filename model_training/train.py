import os
import argparse
import matplotlib.pyplot as plt
from dataset import UTKFaceDataset
from models import build_age_model, build_gender_model
import tensorflow as tf

# Setup GPU if available
physical_devices = tf.config.list_physical_devices('GPU')
if len(physical_devices) > 0:
    tf.config.experimental.set_memory_growth(physical_devices[0], True)

def train(data_dir, epochs=20, batch_size=32, max_samples=None):
    # 1. Load Data
    dataset = UTKFaceDataset(data_dir)
    # data = dataset.get_split_data(test_size=0.2, random_state=42) # REMOVED: Caused double loading
    
    # Load data (supports max_samples for testing)
    X, y_age, y_gender = dataset.load_data(max_samples=max_samples)
    
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_age_train, y_age_test, y_gender_train, y_gender_test = train_test_split(
        X, y_age, y_gender, test_size=0.2, random_state=42
    )

    print(f"Training Data: {X_train.shape}")
    print(f"Test Data: {X_test.shape}")

    # 2. Train Age Model
    print("\n--- Training Age Model ---")
    age_model = build_age_model(input_shape=(128, 128, 3))
    history_age = age_model.fit(
        X_train, y_age_train,
        validation_data=(X_test, y_age_test),
        epochs=epochs,
        batch_size=batch_size
    )
    age_model.save('age_model.h5')
    print("Age model saved to age_model.h5")

    # 3. Train Gender Model
    print("\n--- Training Gender Model ---")
    gender_model = build_gender_model(input_shape=(128, 128, 3))
    history_gender = gender_model.fit(
        X_train, y_gender_train,
        validation_data=(X_test, y_gender_test),
        epochs=epochs,
        batch_size=batch_size
    )
    gender_model.save('gender_model.h5')
    print("Gender model saved to gender_model.h5")

    # Plot results
    plot_history(history_age, 'Age Model', 'mae')
    plot_history(history_gender, 'Gender Model', 'accuracy')

def plot_history(history, title, metric):
    acc = history.history[metric]
    val_acc = history.history['val_' + metric]
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    
    epochs_range = range(len(acc))

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label=f'Training {metric}')
    plt.plot(epochs_range, val_acc, label=f'Validation {metric}')
    plt.legend(loc='lower right')
    plt.title(f'{title} - {metric}')

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.legend(loc='upper right')
    plt.title(f'{title} - Loss')
    plt.savefig(f'{title.replace(" ", "_").lower()}_training.png')
    # plt.show()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, required=True, help='Path to UTKFace dataset')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--max_samples', type=int, default=None, help='Max images to load (for testing)')
    
    args = parser.parse_args()
    
    train(args.data_dir, args.epochs, args.batch_size, args.max_samples)
