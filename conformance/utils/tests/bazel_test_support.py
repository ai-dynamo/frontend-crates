# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Small helpers for executable test fixtures under Bazel."""
from pathlib import Path
import sys

# Bazel runfiles can make sys.executable too long for a Linux script shebang.
STUB_PYTHON = ("/usr/bin/python3" if sys.platform == "linux" and Path("/usr/bin/python3").is_file()
               else sys.executable)
