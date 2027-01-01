import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Conv2D, MaxPooling2D, Dropout, Input, BatchNormalization
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Optional, Dict, Any
from tensorflow.keras.preprocessing.image import DirectoryIterator

class IntervalLogger(tf.keras.callbacks.ProgbarLogger):
    """
    Custom callback for logging training progress at specified intervals.
    This helps reduce console output by only showing progress at certain epoch intervals.
    """
    def __init__(self, verbose: int = 1, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.default_verbose = verbose
        self.epoch_interval = None

    def on_train_begin(self, logs: Optional[Dict[str, float]] = None) -> None:
        super().on_train_begin(logs)
        # Depending on the Keras version, the number of epochs is stored in
        # self.params or in self.epochs, and self.params may be None
        params = self.params or {}
        total_epochs = params.get("epochs") or getattr(self, "epochs", None)
        if total_epochs is None:
            self.epoch_interval = 10
        else:
            self.epoch_interval = max(1, total_epochs // 10)

    def on_epoch_begin(self, epoch: int, *args: Any, **kwargs: Any) -> None:
        if epoch == 0 or (epoch + 1) % self.epoch_interval == 0:
            self.verbose = self.default_verbose
        else:
            self.verbose = 0
        super().on_epoch_begin(epoch, *args, **kwargs)


def train_dataset(batch_size: int = 64) -> Tuple[DirectoryIterator, DirectoryIterator, DirectoryIterator]:
    """
    Prepare and load the training, validation, and test datasets with data augmentation.
    
    Args:
        batch_size (int): Number of samples per batch
        
    Returns:
        tuple: (train_generator, validation_generator, test_generator)
    """
    dir_train = './PetImages/train'
    dir_test = './PetImages/val'

    # Data augmentation configuration for training data
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        zoom_range=0.3,
        rotation_range=50,
        width_shift_range=0.1,
        height_shift_range=0.2,
        horizontal_flip=True,
        vertical_flip=True,
        validation_split=0.1,
    )
    # Only rescale validation data, no augmentation. The same validation_split
    # keeps the training and validation images separate
    val_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.1)
    # Only rescale test data, no augmentation
    test_datagen = ImageDataGenerator(rescale=1./255)

    # Load training data with augmentation
    train = train_datagen.flow_from_directory(
        dir_train,
        target_size=(180, 180),
        batch_size=batch_size,
        subset="training",
        class_mode='categorical'
    )
    # Load validation data without augmentation
    val = val_datagen.flow_from_directory(
        dir_train,
        target_size=(180, 180),
        batch_size=batch_size,
        subset="validation",
        class_mode='categorical'
    )
    # Load test data
    test = test_datagen.flow_from_directory(
        dir_test,
        target_size=(180, 180),
        batch_size=batch_size,
        class_mode='categorical'
    )

    return train, val, test


# With ~36 batches per epoch and 10 epochs the default momentum (0.99) is too
# slow: the moving statistics used for validation and test do not converge and
# the accuracy stays near 50% although the training accuracy grows.
BN_MOMENTUM = 0.9


def CNN() -> Sequential:
    """
    Create and return a CNN model for pet image classification.

    The model is returned uncompiled, it is compiled in train().

    Returns:
        Sequential: A CNN model with the following architecture:
        - Three convolutional blocks with increasing filters (128, 256, 512)
        - Batch normalization and max pooling after each convolution
        - Dense layers with dropout for classification
    """
    model = Sequential()

    # Input Layer
    model.add(Input(shape=(180, 180, 3)))

    # First Convolutional Block with 128 filters
    model.add(Conv2D(128, (3, 3), strides=(2, 2), padding='same', activation='relu'))
    # Batch normalization
    model.add(BatchNormalization(momentum=BN_MOMENTUM))
    # Max pooling
    model.add(MaxPooling2D(pool_size=(3, 3), strides=(2, 2)))

    # Second Convolutional Block with 256 filters
    model.add(Conv2D(256, (3, 3), strides=(2, 2), padding='same', activation='relu'))
    # Batch normalization
    model.add(BatchNormalization(momentum=BN_MOMENTUM))
    # Max pooling
    model.add(MaxPooling2D(pool_size=(3, 3), strides=(2, 2)))

    # Third Convolutional Block with 512 filters
    model.add(Conv2D(512, (3, 3), strides=(2, 2), padding='same', activation='relu'))
    # Batch normalization
    model.add(BatchNormalization(momentum=BN_MOMENTUM))
    # Max pooling
    model.add(MaxPooling2D(pool_size=(3, 3), strides=(2, 2)))

    # Flatten and Dense Layers
    model.add(Flatten())
    # Dense layer with 1024 units and ReLU activation
    model.add(Dense(1024, activation='relu'))
    # Dropout layer with rate 0.3
    model.add(Dropout(0.3))
    # Output Dense layer with 2 units and softmax activation. 2 classes: Cat and Dog
    model.add(Dense(2, activation='softmax'))

    return model


def train(batch_size: int = 32, epochs: int = 10) -> Tuple[Sequential, DirectoryIterator]:
    """
    Train the CNN model on the pet images dataset.
    
    Args:
        batch_size (int): Number of samples per batch
        epochs (int): Number of training epochs
        
    Returns:
        tuple: (trained_model, test_data)
    """
    # Load the data
    train_data, val_data, test_data = train_dataset(batch_size=batch_size)

    # Create and compile the model
    model = CNN()
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy'],
    )

    # Print model summary (summary() prints by itself and returns None)
    model.summary()

    # Train the model
    model.fit(
        train_data,
        validation_data=val_data,
        epochs=epochs,
        callbacks=[IntervalLogger()],
        verbose=0,  # progress is printed by IntervalLogger
    )

    # Evaluate on test set
    test_loss, test_acc = model.evaluate(test_data, verbose=0)
    print(f"Test accuracy: {test_acc:.4f}")

    # Return the model and test data
    return model, test_data


def visualize_augmented_images(train_data: DirectoryIterator) -> None:
    """
    Visualize a batch of augmented training images with their labels.
    
    Args:
        train_data: Training data generator
    """
    # Get a batch of augmented images
    images, labels = next(train_data)
    class_names = {0: 'Cat', 1: 'Dog'}
    
    # Plot the images
    plt.figure(figsize=(10, 10))
    for i in range(min(16, len(images))):  # a batch may be smaller than 16
        plt.subplot(4, 4, i + 1)
        plt.xticks([])
        plt.yticks([])
        plt.grid(False)
        plt.imshow(images[i])
        plt.xlabel(class_names[np.argmax(labels[i])])
    plt.tight_layout()


def visualize_predictions(model: Sequential, test_data: DirectoryIterator) -> None:
    """
    Visualize model predictions on test images.
    
    Args:
        model: Trained CNN model
        test_data: Test data generator
    """
    # Get predictions for the test set
    images, true_labels = next(test_data)
    predictions = model.predict(images)
    class_names = {0: 'Cat', 1: 'Dog'}
    
    # Plot the predictions
    plt.figure(figsize=(15, 15))
    for i in range(min(16, len(images))):  # a batch may be smaller than 16
        plt.subplot(4, 4, i + 1)
        plt.xticks([])
        plt.yticks([])
        plt.grid(False)
        plt.imshow(images[i])
        predicted_class = class_names[np.argmax(predictions[i])]
        true_class = class_names[np.argmax(true_labels[i])]
        plt.xlabel(f"Pred: {predicted_class}\nTrue: {true_class}")
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    # Fixed seed to make the runs comparable
    keras.utils.set_random_seed(42)

    # Load data with augmentation
    train_data, val_data, test_data = train_dataset()
    
    # Visualize augmented images
    visualize_augmented_images(train_data)
    
    # Train the model
    model, test_data = train(epochs=30)
    
    # Visualize predictions
    visualize_predictions(model, test_data)
