import os
from mdtraj import load_xtc
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical

folder_path = '/home/daniel/PycharmProjects/Magisterka/new_128_21'
xtc_folder = os.path.join(folder_path, '128_Box_21_xtcs')

knot_files = {
    "0_1": "0_1_128_traj.xtc",
    "3_1": "3_1_128_traj.xtc",
    "4_1": "4_1_128_traj.xtc",
    "5_1": "5_1_128_traj.xtc",
    "5_2": "5_2_128_traj.xtc",
}

pdb_files = {
    key: os.path.join(folder_path, f"{key}_128", file.replace("_traj.xtc", ".pdb"))
    for key, file in knot_files.items()
}

trajectories = {
    key: load_xtc(os.path.join(xtc_folder, xtc_file), top=pdb_files[key]).xyz
    for key, xtc_file in knot_files.items()
}

data = []
labels = []
label_map = {k: i for i, k in enumerate(knot_files.keys())}

for key, traj in trajectories.items():
    data.extend(traj.reshape(traj.shape[0], -1))
    labels.extend([label_map[key]] * traj.shape[0])

data = np.array(data)
labels = np.array(labels)

scaler = StandardScaler()
data = scaler.fit_transform(data)

X_train, X_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, random_state=42)

y_train = to_categorical(y_train)
y_test = to_categorical(y_test)

# Modified model with hyperparameters from Keras Tuner
model = Sequential()
model.add(Dense(256, activation='relu', input_shape=(X_train.shape[1],)))  # Changed from 128 to 256 units
model.add(Dropout(0.5))  # No change
model.add(Dense(256, activation='relu'))  # Changed from 64 to 256 units
model.add(Dropout(0.5))  # No change
model.add(Dense(len(knot_files), activation='softmax'))  # No change

# Modified learning rate from Keras Tuner
model.compile(optimizer=Adam(learning_rate=0.0001), loss='categorical_crossentropy', metrics=['accuracy'])  # Changed learning rate from 0.001 to 0.0001
model.fit(X_train, y_train, epochs=50, batch_size=32, validation_split=0.1)  # No change

scores = model.evaluate(X_test, y_test)
print("Test loss:", scores[0])
print("Test accuracy:", scores[1])

model.save('knot_classification_model_MLP_after_tuning.h5')
