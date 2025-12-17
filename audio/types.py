# audio/types.py
import numpy as np

AudioChunk = np.ndarray
"""
shape: (N,)
dtype: float32
sample_rate: 16000 Hz
mono
range: [-1.0, 1.0]
"""
