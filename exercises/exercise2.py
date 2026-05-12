#!/usr/bin/env python

from datetime import datetime
time = datetime.now()

import torch

device = torch.device("cuda")

one_d = torch.arange(9, device=device)

print(one_d)

shaped = one_d.view(3, 3)

print(shaped)

print(shaped[:,1])

print(shaped[1,1].item())

print(f"\n\nExecution time: {datetime.now() - time}")