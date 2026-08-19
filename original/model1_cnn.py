import os
import numpy as np
import matplotlib.pyplot as plt
from mdtraj import load_xtc
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from sklearn.utils import shuffle
from tensorflow.keras.layers import Input, Conv1D, MaxPooling1D, Dense, Flatten, Dropout, Add, Activation, BatchNormalization

def plot_learning_curves(history):
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.legend(loc='lower right')
    plt.title('Training and Validation Accuracy')

    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.legend(loc='upper right')
    plt.title('Training and Validation Loss')
    plt.show()


def residual_block(x, filters, kernel_size):
    y = Conv1D(filters, kernel_size, padding='same', activation='relu')(x)
    y = Conv1D(filters, kernel_size, padding='same')(y)
    return Add()([x, y])


folder_path = "/home/daniel/PycharmProjects/Magisterka/closed_knots_6_types_interactions"

knot_folders = {
    "10001": "0_1_128_Box_21",
    "10031": "3_1_128_Box_21",
    "10041": "4_1_128_Box_21",
    "10051": "5_1_128_Box_21",
    "10052": "5_2_128_Box_21",
    "10061": "6_1_128_Box_21"
}


xtc_files = {
    key: f"{folder.split('_')[0]}_{folder.split('_')[1]}_traj.xtc"
    for key, folder in knot_folders.items()
}

pdb_files = {
    key: os.path.join(folder_path, key, f"{folder}.pdb")
    for key, folder in knot_folders.items()
}

trajectories = {
    key: load_xtc(os.path.join(folder_path, key, xtc_files[key]), top=pdb_files[key]).xyz
    for key in knot_folders.keys()
}

data = []
labels = []
label_map = {k: i for i, k in enumerate(knot_folders.keys())}

for key, traj in trajectories.items():
    traj = traj - np.mean(traj, axis=0)
    data.extend(traj.reshape(traj.shape[0], -1))
    labels.extend([label_map[key]] * traj.shape[0])

data = np.array(data)
labels = np.array(labels)

# Shuffle the data
data, labels = shuffle(data, labels, random_state=0)

test_size = int(0.1 * len(data))

# Reserve the last 10% of data for testing
X_test = data[-test_size:]
y_test = labels[-test_size:]

# Remove the test data from the dataset
data = data[:-test_size]
labels = labels[:-test_size]

scaler = StandardScaler()
X_train = scaler.fit_transform(data)
X_test = scaler.transform(X_test)

# One-hot encode the labels
y_train = to_categorical(labels)
y_test = to_categorical(y_test)

# Add a dimension for the channels
X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

# Create a CNN model
inputs = Input(shape=(X_train.shape[1], 1))
x = Conv1D(128, kernel_size=5, activation='relu')(inputs)
x = BatchNormalization()(x)
x = MaxPooling1D(pool_size=2)(x)

x = Conv1D(256, kernel_size=5, activation='relu')(x)
x = BatchNormalization()(x)
x = MaxPooling1D(pool_size=2)(x)
x = Dropout(0.2)(x)

x = Flatten()(x)
x = Dense(512, activation='relu')(x)
x = Dropout(0.2)(x)
outputs = Dense(len(knot_folders), activation='softmax')(x)

model = Model(inputs=inputs, outputs=outputs)

# Train and evaluate the model
model.compile(optimizer=Adam(learning_rate=0.0001), loss='categorical_crossentropy', metrics=['accuracy'])
history = model.fit(X_train, y_train, validation_split=0.1, epochs=50, batch_size=32)
scores = model.evaluate(X_test, y_test)
print("Test loss:", scores[0])
print("Test accuracy:", scores[1])

# Plot learning curves
plot_learning_curves(history)

y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = np.argmax(y_test, axis=1)

# Print classification report
print("\nClassification Report:\n", classification_report(y_true, y_pred_classes))

# Plot confusion matrix
cm = confusion_matrix(y_true, y_pred_classes)
plt.figure(figsize=(10,7))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted labels')
plt.ylabel('True labels')
plt.title('Confusion Matrix')
plt.show()

model_path = "/home/daniel/PycharmProjects/Magisterka/models/model_simpler.h5"
model.save(model_path)
print(f"Model saved at {model_path}")
