#!/usr/bin/env python

from datetime import datetime
time = datetime.now()

import torch


device = torch.device("cpu")
if torch.cuda.is_available():
    device = torch.device("cpu")


a = torch.tensor([1,2], device=device)
b = torch.tensor([3,4], device=device)

c = torch.stack([a, b])
print(c)

c = c.unsqueeze(0)
print(c.shape)

d = torch.zeros([1, 2, 2], device=device)

e = torch.cat([c, d], dim=0)
print(e)
print(e.shape)


print(f"\n\nExecution time: {datetime.now() - time}")