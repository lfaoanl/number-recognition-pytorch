from window import MainWindow
from neural_network import NeuralNetwork, NeuralNetworkTrainer
from dataset import NumberDataset


def main():
    model = NeuralNetwork()

    dataset = NumberDataset(folder="datasets/train")
    testset = NumberDataset(folder="datasets/test")

    trainer = NeuralNetworkTrainer(model, dataset=dataset, testset=testset)
    window = MainWindow(trainer=trainer)

    window.draw()

if __name__ == "__main__":
    main()
    # For testing purposes, we can directly call the trainer here

    # import torch
    # import cv2
    # import numpy as np
    # model = NeuralNetwork()
    # dataset = NumberDataset(folder="data")

    # trainer = NeuralNetworkTrainer(model, dataset=dataset)

    # trainer.train(epochs=20, batch_size=32)

    # with torch.no_grad():
    #     model.eval()
    #     for i in range(10):
    #         img = dataset.load_image(f"data/data{i}_1.png")
    #         img = img.unsqueeze(0)  # Add batch dimension
    #         print(img.shape)
    #         probs = trainer.predict(img)
    #         print(f"Output {i}: {probs.max().item():.4f} for class {probs.argmax().item()}")

