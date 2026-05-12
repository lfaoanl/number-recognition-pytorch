#!/usr/bin/env python

from datetime import datetime
time = datetime.now()

import torch


device = torch.device("cpu")
if torch.cuda.is_available():
    device = torch.device("cuda")

x = torch.rand(100, 100, device=device)

print(x)

y = x @ x

print(y.cpu().numpy())


print(f"\n\nExecution time: {datetime.now() - time}")