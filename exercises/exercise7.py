#!/usr/bin/env python

from datetime import datetime
time = datetime.now()

import torch


device = torch.device("cpu")
if torch.cuda.is_available():
    device = torch.device("cpu")

x = torch.ones(4, 3, device=device)
y = torch.tensor([10, 20, 30], device=device)

z = x + y

print(z)

z[z == 21] = 0

print(z)


print(f"\n\nExecution time: {datetime.now() - time}")