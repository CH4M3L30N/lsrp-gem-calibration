import numpy as np
import matplotlib.pyplot as plt

# check A_t
a = np.load("A.npy")  # по умолчанию allow_pickle=False — безопасно
print("shape:", a.shape)
print("dtype:", a.dtype)
print("min/max:", a.min(), a.max())
