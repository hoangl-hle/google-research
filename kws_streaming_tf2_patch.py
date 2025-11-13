#!/usr/bin/env python3
"""
Patch script to make kws_streaming compatible with TensorFlow 2.15+
Run this after cloning the repo on Kaggle/Colab

Usage:
    python kws_streaming_tf2_patch.py
"""

import os
import re
from pathlib import Path


def patch_file(filepath, patches):
    """Apply patches to a file"""
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()

    original_content = content

    for old_pattern, new_pattern in patches:
        if isinstance(old_pattern, str):
            content = content.replace(old_pattern, new_pattern)
        else:  # regex pattern
            content = re.sub(old_pattern, new_pattern, content)

    if content != original_content:
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(content)
        return True
    return False


def patch_kws_streaming():
    """Main patching function"""

    base_dir = Path("./google-research/kws_streaming")

    if not base_dir.exists():
        print("❌ Error: kws_streaming directory not found!")
        print("   Make sure you've cloned the repo first:")
        print("   !git clone https://github.com/google-research/google-research.git")
        return

    print("🔧 Patching kws_streaming for TensorFlow 2.15+...")

    # Common patches for all Python files
    common_patches = [
        # Fix absl-py import
        ("from absl import logging", "import logging"),

        # Fix TF random seed API
        ("tf.set_random_seed(", "tf.random.set_seed("),

        # Fix contrib (removed in TF 2.x)
        ("tf.contrib.signal", "tf.signal"),
    ]

    # Specific file patches
    specific_patches = {
        "train/model_train_eval.py": [
            # Keep using compat.v1 but make it work with TF 2.15+
            ("tf.disable_eager_execution()",
             "# tf.disable_eager_execution()  # Not needed with compat.v1"),
        ],

        "train/train.py": [
            # Fix ConfigProto
            ("config = tf.ConfigProto()",
             "config = tf.compat.v1.ConfigProto()"),
            ("config.gpu_options.allow_growth = True",
             "config.gpu_options.allow_growth = True  # TF2 compatible"),
        ],

        "data/input_data.py": [
            # Fix string ops
            ("tf.string_split", "tf.strings.split"),
        ],
    }

    patched_count = 0

    # Apply common patches to all .py files
    for py_file in base_dir.rglob("*.py"):
        if py_file.name == "__init__.py":
            continue

        relative_path = py_file.relative_to(base_dir)

        # Get specific patches for this file
        patches = common_patches.copy()
        for pattern, file_patches in specific_patches.items():
            if str(relative_path) == pattern or str(relative_path).endswith(pattern):
                patches.extend(file_patches)

        if patch_file(py_file, patches):
            print(f"  ✓ Patched: {relative_path}")
            patched_count += 1

    print(f"\n✅ Patching complete! Modified {patched_count} files.")
    print("\n📝 Additional manual changes needed:")
    print("   1. TF 2.15+ works better in eager mode")
    print("   2. Some compat.v1 APIs may show deprecation warnings (safe to ignore)")
    print("   3. If errors occur, check the specific line mentioned")

    # Create a requirements file for TF 2.15+
    requirements_tf2 = """# Requirements for kws_streaming with TensorFlow 2.15+
tensorflow>=2.15.0
tensorflow-addons
tensorflow-model-optimization
numpy>=1.23.0
absl-py
"""

    req_file = base_dir / "requirements_tf2.txt"
    with open(req_file, 'w') as f:
        f.write(requirements_tf2)

    print(f"\n📦 Created {req_file}")
    print("   Install with: pip install -r kws_streaming/requirements_tf2.txt")


if __name__ == "__main__":
    patch_kws_streaming()
