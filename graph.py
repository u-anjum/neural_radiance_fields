import torch
import matplotlib.pyplot as plt

metrics = torch.load("training_metrics.pt", map_location="cpu", weights_only=False)

training_loss = metrics["training_loss"]
psnr = metrics["psnr"]

plt.plot(psnr)
plt.show()