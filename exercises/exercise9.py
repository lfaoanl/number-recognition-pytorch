#!/usr/bin/env python

from datetime import datetime
time = datetime.now()

import torch


device = torch.device("cpu")
if torch.cuda.is_available():
    device = torch.device("cpu")


x = torch.rand(3, 3, device=device)
print(x)
y = torch.rand(3, 3, device=device)
print(y)

z = torch.einsum('ii->', x)
print(z)

print(f"\n\nExecution time: {datetime.now() - time}")