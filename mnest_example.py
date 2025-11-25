import tensorflow as tf
import matplotlib.pyplot as plt 
import numpy as np
from tensorflow.keras.layers import Conv2D, Input, Dense, MaxPool2D, BatchNormalization, GlobalAvgPool2D

#three aproaches to build deeo learning model
#1 tf.keras.Sequential
#2 functional aproach : function that returns 0 model
#3 tensorflow.keras.medel : inherit from this clas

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

    print("x_train shape = ", x_train.shape)
    print("y_train shape = ", y_train.shape)
    print("x_test shape = ", x_test.shape)
    print("y_testn shape = ", y_test.shape)

    display_some_examples(x_train,y_train)