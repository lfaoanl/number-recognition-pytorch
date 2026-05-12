#!/usr/bin/env python

from datetime import datetime
time = datetime.now()

import torch

device = torch.device("cuda")

import numpy as np

np_array = np.ones(5)

pt_array = torch.from_numpy(np_array).to(device)

pt_array.add_(1)

print(pt_array)
print(np_array) # Veranderd niet de np_array want die zit op de cpu


new_np_arr = torch.rand(5, device=device)

print(new_np_arr.cpu().numpy())



print(f"\n\nExecution time: {datetime.now() - time}")