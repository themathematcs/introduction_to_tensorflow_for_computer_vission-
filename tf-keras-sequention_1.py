import tensorflow as tf
import matplotlib.pyplot as plt 
import numpy as np
from tensorflow.keras.layers import Conv2D, Input, Dense, MaxPool2D, BatchNormalization, GlobalAvgPool2D

#three aproaches to build deeo learning model
#1 tf.keras.Sequential

model = tf.keras.Sequential(
    [
        Input(shape=(28,28,1)),
        Conv2D(32,(3,3), activation='relu'),#filter -> this are hyper parameters
        Conv2D(64,(3,3), activation='relu'),
        MaxPool2D(),
        BatchNormalization(),

        Conv2D(128,(3,3), activation='relu'),
        MaxPool2D(),
        BatchNormalization(),

        GlobalAvgPool2D(),
        Dense(64, activation='relu'),
        Dense(10, activation='softmax')#10 probabilities sum to 1
    ]
)


def display_some_examples(example,lables):
    plt.figure(figsize=(10,10))

    for i in range(25):

        idx = np.random.randint(0,example.shape[0]-1)
        img = example[idx]
        lable = lables[idx]
        plt.subplot(5,5, i+1)
        plt.title(str(lable))
        plt.tight_layout()
        plt.imshow(img, cmap='gray')

    plt.show()
if __name__ == '__main__':
    (x_train, y_train), (x_test,y_test) = tf.keras.datasets.mnist.load_data()

    if False:
        display_some_examples(x_train,y_train)

    x_train = x_train.astype('float32') / 255
    x_test = x_test.astype('float32')/ 255

    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)

    #model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics='accuracy')
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
#label: 2
#one hot encoding : - if use categorical_crossentropy

    #model training 
    model.fit(x_train, y_train, batch_size=64, epochs=3, validation_split = 0.2)
    #EVALUATION ON THE set
    model.evaluate(x_train,y_train,batch_size=64)