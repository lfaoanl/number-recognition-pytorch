#!/usr/bin/env python

from datetime import datetime
time = datetime.now()

import torch

device = torch.device("cuda")

A = torch.tensor([10, 20, 30], device=device)

B = torch.tensor([2,5,10], device=device)

print(A.div(B))

print(A.add_(5))

print(f"\n\nExecution time: {datetime.now() - time}")