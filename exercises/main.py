#!/usr/bin/env python

from datetime import datetime
time = datetime.now()

import torch

if torch.cuda.is_available():
    print("CUDA is available.")
    print(f"Available CUDA devices: {torch.cuda.device_count()}")
else:
    print("Accelerator is not available.")

device = torch.device("cuda")

x = torch.tensor([
    [1,  2,  3],
    [4,  5,  6],
    [7,  8,  9]
], device="cuda")

y = torch.rand(3, 3, device="cuda")

z = x + y
z = z.to("cpu")
print(z.numpy())


print(f"Execution time: {datetime.now() - time}")