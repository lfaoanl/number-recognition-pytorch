#!/usr/bin/env python

from datetime import datetime
time = datetime.now()

import torch


device = torch.device("cuda")

rand_tensor = torch.rand(3, 3, device=device)

zeros_tensor = torch.zeros(3, 3, dtype=torch.int32, device=device)

result = rand_tensor + zeros_tensor

print(result.dtype)
print(result.device)

print(result)

print(f"Execution time: {datetime.now() - time}")