#!/usr/bin/env python

from datetime import datetime
time = datetime.now()

import torch


device = torch.device("cpu")
if torch.cuda.is_available():
    device = torch.device("cpu")



weights = torch.tensor([1.0, 1.0], requires_grad=True, device=device)
input = torch.tensor([[4.0, 1.0], [5.0, 1.0], [6.0, 1.0], [7.0, 1.0], [9.0, 1.0], [11.0, 1.0], [15.0, 1.0]],device=device)
expected = torch.tensor([1.06, 1.18, 1.24, 1.26, 1.38, 1.42, 1.70], device=device)


for b in range(30):
    total_error = 0
    for i in range(7):
        output = torch.matmul(input[i], weights)
        error = 0.5 * (output - expected[i]) * (output - expected[i])
        total_error += error.item()
        error.backward()
        with torch.no_grad():
            weights.sub_(0.001 * weights.grad)
            weights.grad.zero_()
    print(f"Epoch {b + 1:2d}, Total Error: {total_error:7.3f}, Weights: {weights}")





print(f"\n\nExecution time: {datetime.now() - time}")