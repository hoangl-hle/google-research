# KWS Streaming: TensorFlow 2.15+ Migration Guide

## 📋 Tổng quan

Guide này hướng dẫn chạy code KWS Streaming trên TensorFlow 2.15+ (Kaggle/Colab 2024-2025) thay vì downgrade về TF 2.3.

## ✅ Ưu điểm của việc update code:

1. **Không cần downgrade** - Dùng TF có sẵn trên Kaggle/Colab
2. **Tương thích GPU mới** - CUDA 12.x, cuDNN 8.x+
3. **Performance tốt hơn** - TF 2.15 optimize hơn TF 2.3
4. **Ít conflict** - Không cần uninstall/reinstall packages

## 🔧 Các thay đổi chính

### 1. **Import statements**

#### ❌ Cũ (TF 2.3):
```python
import tensorflow.compat.v1 as tf
tf.disable_eager_execution()
```

#### ✅ Mới (TF 2.15+):
```python
import tensorflow as tf
import tensorflow.compat.v1 as tf1

# Không cần disable eager nữa
# TF 2.15+ tự động handle compat.v1 API
```

### 2. **GPU Configuration**

#### ❌ Cũ:
```python
config = tf.ConfigProto()
config.gpu_options.allow_growth = True
sess = tf.Session(config=config)
tf.keras.backend.set_session(sess)
```

#### ✅ Mới:
```python
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)
```

### 3. **Random seed**

#### ❌ Cũ:
```python
tf.set_random_seed(seed)
```

#### ✅ Mới:
```python
tf.random.set_seed(seed)
```

### 4. **Logging**

#### ❌ Cũ:
```python
from absl import logging
```

#### ✅ Mới (nếu không có absl):
```python
import logging
```

### 5. **String operations**

#### ❌ Cũ:
```python
tf.string_split(...)
```

#### ✅ Mới:
```python
tf.strings.split(...)
```

### 6. **Contrib (removed in TF 2.x)**

#### ❌ Cũ:
```python
tf.contrib.signal.stft
```

#### ✅ Mới:
```python
tf.signal.stft
```

## 📝 File-specific changes

### File: `kws_streaming/train/model_train_eval.py`

```python
# Line ~108: Import
# OLD:
import tensorflow.compat.v1 as tf

# NEW:
import tensorflow as tf
import tensorflow.compat.v1 as tf1

# Line ~250: Random seed
# OLD:
tf.set_random_seed(FLAGS.random_seed)

# NEW:
tf.random.set_seed(FLAGS.random_seed)

# Line ~260: Session setup
# OLD:
config = tf.ConfigProto()
config.gpu_options.allow_growth = True

# NEW:
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
```

### File: `kws_streaming/train/train.py`

```python
# Line ~40: Optimizer
# OLD:
optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

# NEW (same, no change needed - Keras API stable):
optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

# But if using old-style optimizer:
# OLD:
optimizer = tf.train.AdamOptimizer(learning_rate)

# NEW:
optimizer = tf1.train.AdamOptimizer(learning_rate)
```

### File: `kws_streaming/data/input_data.py`

```python
# String operations
# OLD:
features = tf.string_split(...)

# NEW:
features = tf.strings.split(...)
```

### File: `kws_streaming/layers/speech_features.py`

```python
# Signal processing
# OLD (if exists):
stft = tf.contrib.signal.stft(...)

# NEW:
stft = tf.signal.stft(...)
```

## 🚀 Quick Start Script

### 1. **Kaggle Notebook - First Cell:**

```python
# Install dependencies
!pip install tensorflow-addons tensorflow-model-optimization -q

# Clone repo
!git clone https://github.com/google-research/google-research.git
import sys
sys.path.append('./google-research')

# Check TF version
import tensorflow as tf
print(f"TF version: {tf.__version__}")
```

### 2. **Auto-patch script:**

```python
# Quick patch for common issues
import os
import re

def patch_file(filepath, replacements):
    with open(filepath, 'r') as f:
        content = f.read()

    for old, new in replacements.items():
        content = content.replace(old, new)

    with open(filepath, 'w') as f:
        f.write(content)

# Patch main training file
train_file = './google-research/kws_streaming/train/model_train_eval.py'
patches = {
    'tf.set_random_seed(': 'tf.random.set_seed(',
    'from absl import logging': 'import logging',
}
patch_file(train_file, patches)

print("✅ Patched!")
```

### 3. **Run training:**

```python
# Now import and train
from kws_streaming.train import model_train_eval
# Follow normal workflow
```

## ⚠️ Known Issues & Solutions

### Issue 1: `tf.disable_eager_execution()` không cần thiết

**Giải pháp:** Xóa hoặc comment out dòng này. TF 2.15+ tự động xử lý.

### Issue 2: Session API deprecated

**Giải pháp:** Dùng `tf.config` API mới (xem section 2)

### Issue 3: Một số layers có warning

**Giải pháp:** Warnings an toàn để ignore. Code vẫn chạy được.

### Issue 4: TFLite converter API changed

**Giải pháp:**
```python
# OLD:
converter = tf.lite.TFLiteConverter.from_session(...)

# NEW:
converter = tf.lite.TFLiteConverter.from_saved_model(...)
```

## 📊 Testing Compatibility

### Quick test:

```python
import tensorflow as tf
import tensorflow.compat.v1 as tf1

print(f"TF version: {tf.__version__}")

# Test compat.v1 works
try:
    x = tf1.placeholder(tf.float32, [None, 10])
    print("✅ compat.v1 API working")
except Exception as e:
    print(f"❌ Error: {e}")

# Test GPU
print(f"GPU: {tf.config.list_physical_devices('GPU')}")
```

## 🎯 Minimal Changes Approach

**Chỉ cần sửa 3 files chính:**

1. `train/model_train_eval.py` - Main entry point
2. `train/train.py` - Training loop
3. `data/input_data.py` - Data loading

**Các files khác:** Thường không cần sửa hoặc sửa tối thiểu.

## 💡 Pro Tips

1. **Test với model nhỏ trước** (svdf, dnn) trước khi train model lớn
2. **Batch size nhỏ hơn** nếu gặp OOM với GPU mới
3. **Keep both versions** của file trước khi patch
4. **Check warnings** nhưng đừng lo lắng quá - hầu hết là benign

## 📚 Resources

- TF 1.x → 2.x Migration Guide: https://www.tensorflow.org/guide/migrate
- TF compat.v1 API: https://www.tensorflow.org/api_docs/python/tf/compat/v1
- KWS Streaming Paper: https://arxiv.org/abs/2005.06720

## ✅ Success Checklist

- [ ] TF 2.15+ installed
- [ ] No import errors
- [ ] GPU detected (if available)
- [ ] Model trains without errors
- [ ] Accuracy reasonable (~90%+ for toy models)
- [ ] Can convert to TFLite

---

**Good luck!** 🚀

Nếu gặp issue cụ thể, check error message và search trong guide này.
