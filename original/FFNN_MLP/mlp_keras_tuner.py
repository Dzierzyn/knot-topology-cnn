import os
import numpy as np
from mdtraj import load_xtc
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from kerastuner import HyperModel, RandomSearch

folder_path = '/home/daniel/PycharmProjects/Magisterka/new_128_21'
xtc_folder = os.path.join(folder_path, '128_Box_21_xtcs')

knot_files = {
    "0_1": "0_1_128_traj.xtc",
    "3_1": "3_1_128_traj.xtc",
    "4_1": "4_1_128_traj.xtc",
    "5_1": "5_1_128_traj.xtc",
    "5_2": "5_2_128_traj.xtc",
}

# Load trajectories
pdb_files = {
    key: os.path.join(folder_path, f"{key}_128", file.replace("_traj.xtc", ".pdb"))
    for key, file in knot_files.items()
}

trajectories = {
    key: load_xtc(os.path.join(xtc_folder, xtc_file), top=pdb_files[key]).xyz
    for key, xtc_file in knot_files.items()
}

# Preprocess the data
data = []
labels = []
label_map = {k: i for i, k in enumerate(knot_files.keys())}

for key, traj in trajectories.items():
    data.extend(traj.reshape(traj.shape[0], -1))
    labels.extend([label_map[key]] * traj.shape[0])

data = np.array(data)
labels = np.array(labels)

# Standardize the data
scaler = StandardScaler()
data = scaler.fit_transform(data)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, random_state=42)

# Convert labels to categorical
y_train = to_categorical(y_train)
y_test = to_categorical(y_test)


class KnotClassifierHyperModel(HyperModel):
    def __init__(self, input_shape, num_classes):
        self.input_shape = input_shape
        self.num_classes = num_classes

    def build(self, hp):
        model = Sequential()
        model.add(Dense(hp.Int('units', min_value=32, max_value=256, step=32), activation='relu',
                        input_shape=self.input_shape))
        model.add(Dropout(hp.Float('dropout_1', min_value=0.1, max_value=0.5, step=0.1)))
        model.add(Dense(hp.Int('units', min_value=32, max_value=128, step=32), activation='relu'))
        model.add(Dropout(hp.Float('dropout_2', min_value=0.1, max_value=0.5, step=0.1)))
        model.add(Dense(self.num_classes, activation='softmax'))

        model.compile(
            optimizer=Adam(learning_rate=hp.Float('learning_rate', min_value=1e-4, max_value=1e-2, sampling='LOG')),
            loss='categorical_crossentropy',
            metrics=['accuracy'])
        return model


# Create the hypermodel
hypermodel = KnotClassifierHyperModel(input_shape=(X_train.shape[1],), num_classes=len(knot_files))

# Define the tuner
tuner = RandomSearch(
    hypermodel,
    objective='val_accuracy',
    max_trials=30,
    seed=42,
    project_name='knot_classification_tuning'
)

# Search for the best hyperparameters
tuner.search(X_train, y_train, epochs=50, batch_size=32, validation_split=0.1)

# Get the optimal hyperparameters
best_hp = tuner.get_best_hyperparameters(num_trials=1)[0]

# Build the best model
best_model = hypermodel.build(best_hp)

# Train the best model
best_model.fit(X_train, y_train, epochs=50, batch_size=32, validation_split=0.1)

# Evaluate the best model
scores = best_model.evaluate(X_test, y_test)
print("Test loss:", scores[0])
print("Test accuracy:", scores[1])

# Save the best model
best_model.save('knot_classification_best_model.h5')
