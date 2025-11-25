#three aproaches to build deeo learning model
#1 tf.keras.Sequential
************************************************************************
        model = tf.keras.Sequential(
    [
        Input(shape=(28,28,1)),#has to be 28 by 28 for image we used and 1 for grayscale
        Conv2D(32,(3,3), activation='relu')#filter -> this are hyper parameters
        Conv2D(64,(3,3), activation='relu')
        MaxPool2D(),
        BatchNormalization(),

        Conv2D(128,(3,3), activation='relu')
        MaxPool2D(),
        BatchNormalization(),

        GlobalAvgPool2D()
        Dense(64, activation='relu'),
        Dense(10, activation='softmax')#10 probabilities sum to 1
    ]
)
**************************************************************
#2 functional aproach : function that returns 0 model
#3 tensorflow.keras.medel : inherit from this clas