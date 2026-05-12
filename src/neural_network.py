import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np

class NeuralNetwork(nn.Module):
    def __init__(self):
        super(NeuralNetwork, self).__init__()

        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)

        self.pool = nn.MaxPool2d(2, 2)

        # after pooling:
        # 48x32 → 24x16 → 12x8

        # fc stands for "fully connected layer 1", fc2 for "fully connected layer 2"
        self.fc1 = nn.Linear(32 * 12 * 8, 128)
        self.fc2 = nn.Linear(128, 10)

        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))  # (16, 24, 16)
        x = self.pool(F.relu(self.conv2(x)))  # (32, 12, 8)

        x = torch.flatten(x, 1)

        x = F.relu(self.fc1(x))
        x = self.dropout(x)

        x = self.fc2(x)  # logits (NO sigmoid!)

        return x

class NeuralNetworkTrainer:
    def __init__(self, model, learning_rate=0.001, dataset=None, testset=None):
        self.model = model
        self.dataset = dataset
        self.testset = testset
        self.outputs = {
            "loss": None,
            "accuracy": None,
            "epochs": 0
        }
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)

    def train(self, epochs=10, batch_size=32):
        dataloader = DataLoader(self.dataset, batch_size=batch_size, shuffle=True)
        

        for epoch in range(epochs):
            for inputs, labels in dataloader:
                # Zero the parameter gradients
                self.optimizer.zero_grad()

                # Forward pass
                outputs = self.model(inputs)

                # Calculate error and backpropagate
                loss = self.criterion(outputs, labels)
                loss.backward()

                # Update weights
                self.optimizer.step()

            print(f'Epoch {epoch+1:2n}: Loss was {loss/len(dataloader):.6f}')
        self.outputs["loss"] = loss.item()
        self.outputs["accuracy"] = self.evaluate()
        self.outputs["epochs"] += epochs
        

        
    def predict(self, img):
        self.model.eval()
        with torch.no_grad():
            output = self.model(img)
            probs = torch.softmax(output, dim=1)
            return Probs(probs.squeeze().cpu().numpy())
        
    def evaluate(self):
        if self.testset is None:
            return None
        dataloader = DataLoader(self.testset, batch_size=32, shuffle=False)
        correct = 0
        total = 0

        with torch.no_grad():
            for inputs, labels in dataloader:
                outputs = self.model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        accuracy = correct / total
        return accuracy

class Probs:
    def __init__(self, probs):
        self.probs = np.array(probs)

    def best_class(self):
        return int(np.argmax(self.probs))

    def best_probability(self):
        return float(np.max(self.probs))

    def as_list(self):
        return self.probs.tolist()

    def __repr__(self):
        return f"Probs({self.probs})"