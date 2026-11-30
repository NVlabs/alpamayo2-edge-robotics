# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Policy interface: history selection, the request protocol, output units, serving.

``history``, ``wire``, ``waypoints`` and ``client`` need only numpy and run on Python 3.9, so
they are safe to import inside the habitat process; ``server`` loads torch, transformers and the
model code and belongs in the process that holds the model.
"""
