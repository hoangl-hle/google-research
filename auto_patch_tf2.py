#!/usr/bin/env python3
"""
Auto-patch script for KWS Streaming to work with TensorFlow 2.15+
Run this in Kaggle/Colab after cloning the repo

Usage in Kaggle notebook:
    !wget https://raw.githubusercontent.com/.../auto_patch_tf2.py
    !python auto_patch_tf2.py

Or directly:
    exec(open('auto_patch_tf2.py').read())
"""

import os
import sys
from pathlib import Path


def apply_patches():
    """Apply all necessary patches for TF 2.15+ compatibility"""

    print("🔧 Auto-patching KWS Streaming for TensorFlow 2.15+\n")

    base_path = Path("./google-research/kws_streaming")

    if not base_path.exists():
        print("❌ Error: google-research/kws_streaming not found!")
        print("   Run this first: !git clone https://github.com/google-research/google-research.git")
        return False

    patches_applied = 0

    # ==========================================
    # Patch 1: model_train_eval.py
    # ==========================================
    file1 = base_path / "train/model_train_eval.py"
    print(f"📝 Patching {file1.name}...")

    with open(file1, 'r') as f:
        content = f.read()

    original = content

    # Fix imports
    content = content.replace(
        "import tensorflow.compat.v1 as tf",
        "import tensorflow as tf\nimport tensorflow.compat.v1 as tf1"
    )

    # Fix random seed
    content = content.replace(
        "tf.set_random_seed(",
        "tf.random.set_seed("
    )

    # Fix logging (fallback to standard logging)
    if "from absl import logging" in content:
        content = content.replace(
            "from absl import logging",
            "try:\n  from absl import logging\nexcept ImportError:\n  import logging"
        )

    if content != original:
        with open(file1, 'w') as f:
            f.write(content)
        print("   ✅ Patched model_train_eval.py")
        patches_applied += 1
    else:
        print("   ⏭️  No changes needed")

    # ==========================================
    # Patch 2: train.py
    # ==========================================
    file2 = base_path / "train/train.py"
    if file2.exists():
        print(f"📝 Patching {file2.name}...")

        with open(file2, 'r') as f:
            content = f.read()

        original = content

        # Fix ConfigProto if exists
        content = content.replace(
            "tf.ConfigProto()",
            "tf.compat.v1.ConfigProto()"
        )

        # Fix Session if exists
        content = content.replace(
            "tf.Session(",
            "tf.compat.v1.Session("
        )

        if content != original:
            with open(file2, 'w') as f:
                f.write(content)
            print("   ✅ Patched train.py")
            patches_applied += 1
        else:
            print("   ⏭️  No changes needed")

    # ==========================================
    # Patch 3: input_data.py
    # ==========================================
    file3 = base_path / "data/input_data.py"
    if file3.exists():
        print(f"📝 Patching {file3.name}...")

        with open(file3, 'r') as f:
            content = f.read()

        original = content

        # Fix string operations
        content = content.replace(
            "tf.string_split",
            "tf.strings.split"
        )

        if content != original:
            with open(file3, 'w') as f:
                f.write(content)
            print("   ✅ Patched input_data.py")
            patches_applied += 1
        else:
            print("   ⏭️  No changes needed")

    # ==========================================
    # Patch 4: Fix contrib references (if any)
    # ==========================================
    print(f"📝 Scanning for tf.contrib references...")
    contrib_fixes = 0

    for py_file in base_path.rglob("*.py"):
        with open(py_file, 'r') as f:
            content = f.read()

        if "tf.contrib" in content:
            original = content

            # Fix signal operations
            content = content.replace(
                "tf.contrib.signal",
                "tf.signal"
            )

            # Fix framework
            content = content.replace(
                "tf.contrib.framework",
                "tf.compat.v1.train"
            )

            if content != original:
                with open(py_file, 'w') as f:
                    f.write(content)
                print(f"   ✅ Fixed contrib in {py_file.name}")
                contrib_fixes += 1

    if contrib_fixes > 0:
        print(f"   ✅ Fixed {contrib_fixes} files with tf.contrib")
        patches_applied += contrib_fixes
    else:
        print("   ⏭️  No tf.contrib references found")

    # ==========================================
    # Create helper file for GPU setup
    # ==========================================
    helper_file = base_path / "tf2_gpu_setup.py"
    print(f"📝 Creating GPU setup helper...")

    gpu_setup_code = '''"""
TensorFlow 2.15+ GPU Setup Helper
Import this at the beginning of your training script
"""

import tensorflow as tf


def setup_gpu(memory_limit_mb=None):
    """
    Configure GPU for TensorFlow 2.15+

    Args:
        memory_limit_mb: Optional memory limit in MB (e.g., 4096 for 4GB)
    """
    gpus = tf.config.list_physical_devices('GPU')

    if gpus:
        try:
            # Enable memory growth
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)

            # Optional: Set memory limit
            if memory_limit_mb:
                tf.config.set_logical_device_configuration(
                    gpus[0],
                    [tf.config.LogicalDeviceConfiguration(
                        memory_limit=memory_limit_mb)]
                )

            logical_gpus = tf.config.list_logical_devices('GPU')
            print(f"✅ GPU configured: {len(gpus)} Physical GPUs, "
                  f"{len(logical_gpus)} Logical GPUs")

            return True

        except RuntimeError as e:
            print(f"❌ GPU setup error: {e}")
            return False
    else:
        print("⚠️  No GPU found, using CPU")
        return False


def check_tf_version():
    """Check TensorFlow version and compatibility"""
    print(f"TensorFlow version: {tf.__version__}")

    # Check if compat.v1 is available
    try:
        import tensorflow.compat.v1 as tf1
        print("✅ tf.compat.v1 available")
        return True
    except ImportError:
        print("❌ tf.compat.v1 not available!")
        return False


if __name__ == "__main__":
    check_tf_version()
    setup_gpu()
'''

    with open(helper_file, 'w') as f:
        f.write(gpu_setup_code)

    print("   ✅ Created tf2_gpu_setup.py")

    # ==========================================
    # Create quick start example
    # ==========================================
    example_file = base_path / "tf2_quickstart.py"
    print(f"📝 Creating quickstart example...")

    quickstart_code = '''"""
Quick Start Example for TensorFlow 2.15+
"""

import sys
sys.path.append('./google-research')

# Setup GPU first
from kws_streaming.tf2_gpu_setup import setup_gpu, check_tf_version

check_tf_version()
setup_gpu()

# Now import TensorFlow
import tensorflow as tf

# Import KWS modules
from kws_streaming.models import model_params
from kws_streaming.models import model_flags
from kws_streaming.models import models

print("\\n✅ All imports successful!")
print(f"   TF version: {tf.__version__}")
print(f"   GPU available: {len(tf.config.list_physical_devices('GPU')) > 0}")

# Example: Create a simple model
MODEL_NAME = 'svdf'
FLAGS = model_params.HOTWORD_MODEL_PARAMS[MODEL_NAME]

# Set minimal config for testing
FLAGS.data_dir = './data2/'
FLAGS.train_dir = './models/test/'

# Update flags
flags = model_flags.update_flags(FLAGS)

# Create model
model = models.MODELS[flags.model_name](flags)
print(f"\\n✅ Created {MODEL_NAME} model")
print(f"   Parameters: {model.count_params():,}")

model.summary()
'''

    with open(example_file, 'w') as f:
        f.write(quickstart_code)

    print("   ✅ Created tf2_quickstart.py")

    # ==========================================
    # Summary
    # ==========================================
    print("\n" + "="*50)
    print(f"✅ Patching complete! Applied {patches_applied} patches.")
    print("="*50)

    print("\n📚 Next steps:")
    print("1. Test import:")
    print("   python -c 'from kws_streaming.tf2_gpu_setup import setup_gpu; setup_gpu()'")
    print("\n2. Run quickstart:")
    print("   python google-research/kws_streaming/tf2_quickstart.py")
    print("\n3. Follow normal training workflow")
    print("   (Download data, configure model, train)")

    print("\n💡 Tips:")
    print("- Use tf2_gpu_setup.py for GPU configuration")
    print("- Check TF2_MIGRATION_GUIDE.md for detailed changes")
    print("- Start with small models (svdf, dnn) for testing")

    return True


if __name__ == "__main__":
    success = apply_patches()
    sys.exit(0 if success else 1)
