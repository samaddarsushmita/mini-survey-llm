import sys
import torch
import numpy as np

print("Python executable:")
print(sys.executable)

print("\nPyTorch version:")
print(torch.__version__)

print("\nNumPy test:")
x = np.array([1, 2, 3])
print(x)
print("Mean:", x.mean())

print("\nTorch test:")
t = torch.tensor([1.0, 2.0, 3.0])
print(t)
print("Mean:", t.mean().item())

print("\nSetup is working.")