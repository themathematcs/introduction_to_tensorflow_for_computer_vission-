import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.datasets import boston_housing
import tensorflow as tf
import matplotlib.pyplot as plt

# --- Configuration ---
SEED_VALUE = 42
# Fix seed to make training deterministic.
np.random.seed(SEED_VALUE)
tf.random.set_seed(SEED_VALUE)

# --- Load and Prepare Data ---
# Load dataset.
(X_train, y_train), (X_test, y_test) = boston_housing.load_data()

# We are only interested in the "Average Number of Rooms" feature (index 5)
boston_features = {
    'Average Number of Rooms': 5,
}

# Select only the 1D feature array
X_train_1d = X_train[:, boston_features['Average Number of Rooms']]
X_test_1d = X_test[:, boston_features['Average Number of Rooms']]

# --- Function Definitions ---

def plot_loss(history):
    """Plots the training and validation loss over epochs."""
    plt.figure(figsize=(20, 5))
    plt.plot(history.history['loss'], 'g', label='Training Loss')
    plt.plot(history.history['val_loss'], 'b', label='Validation Loss')
    plt.xlim([0, 100])
    plt.ylim([0, 300])
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Model Loss Over Epochs')
    plt.legend()
    plt.grid(True)
    plt.show() # Display the loss plot

def plot_data(x_data, y_data, x, y, title=None):
    """Plots the original data points and the model's linear prediction line."""
    plt.figure(figsize=(15, 5))
    plt.scatter(x_data, y_data, label='Ground Truth', color='green', alpha=0.5)
    plt.plot(x, y, color='k', linewidth=3, label='Model Predictions (Linear Fit)')
    plt.xlim([3, 9])
    plt.ylim([0, 60])
    plt.xlabel('Average Number of Rooms')
    plt.ylabel('Price [$K]')
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.show() # Display the prediction plot

# --- Step 1: Initial Scatter Plot (Before Training) ---
plt.figure(figsize=(15, 5))
plt.xlabel('Average Number of Rooms')
plt.ylabel('Median Price [$K]')
plt.grid("on")
plt.scatter(X_train_1d, y_train, color='green', alpha=0.5)
plt.title('Boston Housing Data: Rooms vs. Price')
plt.show() # Display the initial scatter plot

# --- Step 2: Build and Compile Model ---
model = Sequential()
# Define the model consisting of a single neuron (linear regression).
model.add(Dense(units=1, input_shape=(1,)))

# Display a summary of the model architecture.
model.summary()

# FIX: Changed 'lr=.005' to 'learning_rate=.005'
model.compile(
    optimizer=tf.keras.optimizers.RMSprop(learning_rate=.005),
    loss='mse' # Mean Squared Error is standard for regression
)

# --- Step 3: Train the Model ---
# Train the model for 101 epochs.
print("\nStarting model training...")
history = model.fit(
    X_train_1d, 
    y_train, 
    batch_size=16, 
    epochs=101, 
    validation_split=0.3,
    verbose=0 # Set to 1 or 2 to see epoch output
)
print("Training complete.")

# --- Step 4: Analyze Loss ---
plot_loss(history)

# --- Step 5: Predict Specific Values ---
# Predict the median price of a home with [3, 4, 5, 6, 7] rooms.
x_predict = [3, 4, 5, 6, 7]
y_pred = model.predict(x_predict)

print("\n--- Predictions ---")
for idx in range(len(x_predict)):
    # Rounding the price to one decimal place for display
    print("Predicted price of a home with {} rooms: ${:.1f}K".format(x_predict[idx], y_pred[idx][0]))
print("-------------------")

# --- Step 6: Generate Prediction Line ---
# Generate feature data that spans the range of interest for the independent variable.
x_line = tf.linspace(3, 9, 100) # Use 100 points for a smooth line

# Use the model to predict the dependent variable (the line).
y_line = model.predict(x_line)

# --- Step 7: Plot Results ---
plot_data(X_train_1d, y_train, x_line, y_line, title='Model Fit on Training Dataset')

plot_data(X_test_1d, y_test, x_line, y_line, title='Model Fit on Test Dataset')

