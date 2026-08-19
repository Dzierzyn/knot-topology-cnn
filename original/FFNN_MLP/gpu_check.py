import tensorflow as tf

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print("Number of GPUs available:", len(gpus))
    for gpu in gpus:
        print("GPU:", gpu)
else:
    print("No GPU devices found")
