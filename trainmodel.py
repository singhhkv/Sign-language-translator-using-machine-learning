# trainmodel.py
import os
import numpy as np
from function import *   # keeps your existing definitions: DATA_PATH, actions, no_sequences, sequence_length, etc.
from sklearn.model_selection import train_test_split
from keras.utils import to_categorical
from keras.models import Sequential
from keras.layers import LSTM, Dense
from keras.callbacks import TensorBoard, EarlyStopping

# --------------------------
# Utility: robust loader
# --------------------------
def load_frame_npy(path):
    """
    Load a .npy frame file robustly:
    - allows pickle for local trusted files
    - converts lists/object arrays to numeric numpy arrays
    - flattens to 1D vector (frame feature vector)
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    data = np.load(path, allow_pickle=True)

    # If it's a list/tuple -> convert to numeric array
    if isinstance(data, (list, tuple)):
        try:
            data = np.array(data, dtype=float)
        except Exception as e:
            raise ValueError(f"Could not convert list/tuple to numeric array for file {path}: {e}")

    # If it's an ndarray of dtype object -> try to convert via tolist()
    if isinstance(data, np.ndarray) and data.dtype == object:
        try:
            data = np.array(data.tolist(), dtype=float)
        except Exception as e:
            raise ValueError(f"Could not coerce object ndarray to numeric for file {path}: {e}")

    # Final numeric check
    if not isinstance(data, np.ndarray) or not np.issubdtype(data.dtype, np.number):
        raise ValueError(f"Loaded file is not numeric: {path} (type={type(data)}, dtype={getattr(data,'dtype',None)})")

    # Flatten to a 1D feature vector per frame (consistent shape expected)
    return data.flatten()

# --------------------------
# Prepare dataset
# --------------------------
label_map = {label: num for num, label in enumerate(actions)}
sequences, labels = [], []
bad_files = []

for action in actions:
    for sequence in range(no_sequences):
        window = []
        for frame_num in range(sequence_length):
            path = os.path.join(DATA_PATH, action, str(sequence), f"{frame_num}.npy")
            try:
                res = load_frame_npy(path)
            except Exception as e:
                bad_files.append((path, str(e)))
                # Raise here so you can immediately see and fix data collection issues.
                # If you prefer to skip bad files, replace the next line with `continue` and handle imbalanced sequences.
                raise

            window.append(res)
        sequences.append(window)
        labels.append(label_map[action])

# Convert to numpy arrays
X = np.array(sequences)
y = to_categorical(labels).astype(int)

# Basic sanity checks
print(f"Loaded dataset: X.shape = {X.shape}, X.dtype = {X.dtype}")
print(f"Labels shape: y.shape = {y.shape}")
if len(bad_files) > 0:
    print("Some files failed to load:")
    for p, err in bad_files:
        print(p, "->", err)

# Ensure consistent feature size per frame
_, seq_len, feat_len = X.shape
print(f"Sequence length (frames): {seq_len}, Features per frame: {feat_len}")
expected_seq_len = sequence_length
if seq_len != expected_seq_len:
    raise ValueError(f"Loaded sequence length {seq_len} does not match expected {expected_seq_len}.")

# --------------------------
# Train/test split
# --------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.05, random_state=42, shuffle=True)

# --------------------------
# Model
# --------------------------
log_dir = os.path.join('Logs')
os.makedirs(log_dir, exist_ok=True)
tb_callback = TensorBoard(log_dir=log_dir)
es = EarlyStopping(monitor='val_categorical_accuracy', patience=12, restore_best_weights=True, verbose=1)

model = Sequential()
model.add(LSTM(64, return_sequences=True, activation='relu', input_shape=(X.shape[1], X.shape[2])))
model.add(LSTM(128, return_sequences=True, activation='relu'))
model.add(LSTM(64, return_sequences=False, activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(len(actions), activation='softmax'))

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])

# Fit with validation data and callbacks
history = model.fit(
    X_train, y_train,
    epochs=200,
    validation_data=(X_test, y_test),
    callbacks=[tb_callback, es],
    verbose=1
)

model.summary()

# --------------------------
# Save model
# --------------------------
model_json = model.to_json()
with open("model.json", "w") as json_file:
    json_file.write(model_json)
model.save('model.h5')

print("Training complete. model.h5 and model.json saved.")
