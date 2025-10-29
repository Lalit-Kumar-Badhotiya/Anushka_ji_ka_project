import numpy as np
import matplotlib.pyplot as plt
from keras.datasets import mnist
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from keras.utils import to_categorical
import cv2

# Load and preprocess the MNIST dataset
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train = np.expand_dims(x_train, axis=-1)
x_test = np.expand_dims(x_test, axis=-1)
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0
y_train = to_categorical(y_train, num_classes=10)
y_test = to_categorical(y_test, num_classes=10)

# Build the CNN Model
Anushka_ji = Sequential()
Anushka_ji.add(Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)))
Anushka_ji.add(MaxPooling2D((2, 2)))
Anushka_ji.add(Conv2D(64, (3, 3), activation='relu'))
Anushka_ji.add(MaxPooling2D((2, 2)))
Anushka_ji.add(Flatten())
Anushka_ji.add(Dense(128, activation='relu'))
Anushka_ji.add(Dense(10, activation='softmax'))

# Compile the Model
Anushka_ji.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train the Model
Anushka_ji.fit(x_train, y_train, batch_size=128, epochs=10, validation_data=(x_test, y_test))

# Evaluate the Model
_, accuracy = Anushka_ji.evaluate(x_test, y_test)
print('Accuracy: {:.2f}%'.format(accuracy * 100))

Anushka_ji.save('mnist_model.h5')    # we will save our Model with name : mnist.h5