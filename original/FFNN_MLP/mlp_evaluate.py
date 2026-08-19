import os
import numpy as np
from mdtraj import load_xtc
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, classification_report
from tensorflow.keras.models import load_model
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

# Load trajectories (same as the previous script)
pdb_files = {
    key: os.path.join(folder_path, f"{key}_128", file.replace("_traj.xtc", ".pdb"))
    for key, file in knot_files.items()
}

trajectories = {
    key: load_xtc(os.path.join(xtc_folder, xtc_file), top=pdb_files[key]).xyz
    for key, xtc_file in knot_files.items()
}

# Preprocess the data (same as the previous script)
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

# Load the saved model
loaded_model = load_model('knot_classification_best_model.h5')

# Print the model summary (architecture and hyperparameters)
loaded_model.summary()

# Evaluate the model on the test dataset
scores = loaded_model.evaluate(X_test, y_test)
print("Test loss:", scores[0])
print("Test accuracy:", scores[1])

# Get the predicted probabilities for the test set
y_pred_prob = loaded_model.predict(X_test)

# Convert the predicted probabilities to class labels
y_pred = np.argmax(y_pred_prob, axis=1)
y_true = np.argmax(y_test, axis=1)

# Compute and print the desired metrics
precision = precision_score(y_true, y_pred, average='weighted')
recall = recall_score(y_true, y_pred, average='weighted')
f1 = f1_score(y_true, y_pred, average='weighted')
confusion = confusion_matrix(y_true, y_pred)

print("Precision:", precision)
print("Recall:", recall)
print("F1-score:", f1)
print("Confusion matrix:\n", confusion)

# Alternatively, you can use the classification_report to get a detailed report
report = classification_report(y_true, y_pred)
print("Classification report:\n", report)
