"""
Kaggle Notebook: KWS Streaming with TensorFlow 2.15+
Copy các cells này vào Kaggle notebook
"""

# ============================================
# CELL 1: Clone repo và setup
# ============================================
"""
!git clone https://github.com/google-research/google-research.git
import sys
sys.path.append('./google-research')
"""

# ============================================
# CELL 2: Check TensorFlow version
# ============================================
"""
import tensorflow as tf
print(f"TensorFlow version: {tf.__version__}")
print(f"GPU available: {len(tf.config.list_physical_devices('GPU')) > 0}")

# Should show: 2.15.x or 2.16.x
"""

# ============================================
# CELL 3: Install additional dependencies
# ============================================
"""
# TF 2.15+ cần cài thêm:
!pip install tensorflow-addons -q
!pip install tensorflow-model-optimization -q
"""

# ============================================
# CELL 4: Patch code để tương thích TF 2.15+
# ============================================
"""
# Key changes for TF 2.15+ compatibility

# Change 1: Import style
import tensorflow as tf
import tensorflow.compat.v1 as tf1

# Change 2: Không cần disable eager (TF2 auto handles compat.v1)
# tf1.disable_eager_execution()  # KHÔNG CẦN NỮA

# Change 3: Session setup cho TF 2.15+
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)
"""

# ============================================
# CELL 5: Quick patch cho main files
# ============================================
"""
# Patch model_train_eval.py
import os

# Read file
train_file = './google-research/kws_streaming/train/model_train_eval.py'
with open(train_file, 'r') as f:
    content = f.read()

# Apply fixes
content = content.replace(
    'tf.set_random_seed(',
    'tf.random.set_seed('
)

content = content.replace(
    'from absl import logging',
    'import logging'
)

# Write back
with open(train_file, 'w') as f:
    f.write(content)

print("✅ Patched model_train_eval.py")
"""

# ============================================
# CELL 6: Download data
# ============================================
"""
import os
import tarfile
import urllib.request

# Create data directory
DATA_PATH = './data2/'
os.makedirs(DATA_PATH, exist_ok=True)

# Download Speech Commands V2
DATA_URL = "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
archive_path = os.path.join(DATA_PATH, 'speech_commands_v0.02.tar.gz')

if not os.path.exists(archive_path):
    print("Downloading dataset (~2.3GB)...")
    urllib.request.urlretrieve(DATA_URL, archive_path)
    print("Extracting...")
    with tarfile.open(archive_path) as tar:
        tar.extractall(DATA_PATH)
    print("✅ Dataset ready!")
else:
    print("✅ Dataset already exists")
"""

# ============================================
# CELL 7: Setup model with TF 2.15+ compatible code
# ============================================
"""
import json
import sys
sys.path.append('./google-research')

# Import with TF 2.15+
import tensorflow as tf
import tensorflow.compat.v1 as tf1

# Configure GPU
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print(f"✅ Using GPU: {gpus}")
else:
    print("⚠️ No GPU found, using CPU")

# Import KWS modules
from kws_streaming.models import model_params
from kws_streaming.models import model_flags
from kws_streaming.models import models
from kws_streaming.train import train
from kws_streaming.train import test

# Get model config
MODEL_NAME = 'svdf'  # Start with simple model
FLAGS = model_params.HOTWORD_MODEL_PARAMS[MODEL_NAME]

# Set paths
FLAGS.data_dir = './data2/'
FLAGS.train_dir = f'./models/{MODEL_NAME}/'

# Create model directory
os.makedirs(FLAGS.train_dir, exist_ok=True)

# Configure training (toy example)
FLAGS.train = 1
FLAGS.how_many_training_steps = '100,100,100'  # Quick test
FLAGS.learning_rate = '0.001,0.0005,0.0001'
FLAGS.batch_size = 64

# Speech features
FLAGS.mel_upper_edge_hertz = 7000
FLAGS.window_size_ms = 40.0
FLAGS.window_stride_ms = 20.0
FLAGS.mel_num_bins = 40
FLAGS.dct_num_features = 20
FLAGS.feature_type = 'mfcc_op'
FLAGS.preprocess = 'raw'

# Data augmentation
FLAGS.resample = 0.15
FLAGS.time_shift_ms = 100

# Update flags
flags = model_flags.update_flags(FLAGS)

# Save config
with open(os.path.join(flags.train_dir, 'flags.json'), 'w') as f:
    json.dump(flags.__dict__, f, indent=2, default=str)

print(f"✅ Config saved to {flags.train_dir}")
"""

# ============================================
# CELL 8: Create and visualize model
# ============================================
"""
# Create model
model = models.MODELS[flags.model_name](flags)

# Visualize
model.summary()

print(f"\\n✅ Model created: {flags.model_name}")
print(f"   Total params: {model.count_params():,}")
"""

# ============================================
# CELL 9: Train model
# ============================================
"""
# Train with TF 2.15+
# The train function is compatible with TF2 if we patched correctly
try:
    train.train(flags)
    print("✅ Training completed!")
except Exception as e:
    print(f"❌ Training error: {e}")
    print("\\nTroubleshooting:")
    print("1. Check if data is downloaded correctly")
    print("2. Try reducing batch_size if OOM error")
    print("3. Check specific error message above")
"""

# ============================================
# CELL 10: Evaluate model
# ============================================
"""
# Evaluate on test set
folder_name = 'tf'
try:
    test.tf_non_stream_model_accuracy(flags, folder_name)
    print("✅ Evaluation completed!")

    # Check accuracy
    acc_file = os.path.join(flags.train_dir, folder_name, 'tf_non_stream_model_accuracy.txt')
    if os.path.exists(acc_file):
        with open(acc_file, 'r') as f:
            print(f"\\nAccuracy: {f.read()}")
except Exception as e:
    print(f"❌ Evaluation error: {e}")
"""

# ============================================
# CELL 11: Convert to TFLite
# ============================================
"""
from kws_streaming.train import convert

# Convert to TFLite for deployment
try:
    # Non-streaming mode
    saved_model_path = os.path.join(flags.train_dir, 'non_stream')
    tflite_path = os.path.join(flags.train_dir, 'model.tflite')

    converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_path)

    # Post-training quantization
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    tflite_model = converter.convert()

    with open(tflite_path, 'wb') as f:
        f.write(tflite_model)

    print(f"✅ TFLite model saved: {tflite_path}")
    print(f"   Size: {len(tflite_model)/1024:.1f} KB")

except Exception as e:
    print(f"⚠️ TFLite conversion error: {e}")
    print("   Model may still work for training/inference")
"""
