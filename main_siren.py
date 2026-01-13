import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from dataset import get_rays
from model_siren import NerfSiren
from ml_helpers import training

batch_size = 1024

o, d, target_px_values = get_rays('fox', mode='train')
dataloader = DataLoader(torch.cat((torch.from_numpy(o).reshape(-1, 3).type(torch.float),
                                   torch.from_numpy(d).reshape(-1, 3).type(torch.float),
                                   torch.from_numpy(target_px_values).reshape(-1, 3).type(torch.float)), dim=1),
                       batch_size=batch_size, shuffle=True)


dataloader_warmup = DataLoader(torch.cat((torch.from_numpy(o).reshape(90, 400, 400, 3)[:, 100:300, 100:300, :].reshape(-1, 3).type(torch.float),
                               torch.from_numpy(d).reshape(90, 400, 400, 3)[:, 100:300, 100:300, :].reshape(-1, 3).type(torch.float),
                               torch.from_numpy(target_px_values).reshape(90, 400, 400, 3)[:, 100:300, 100:300, :].reshape(-1, 3).type(torch.float)), dim=1),
                       batch_size=batch_size, shuffle=True)


test_o, test_d, test_target_px_values = get_rays('fox', mode='test')

device = 'cuda'

tn = 8.
tf = 12.
nb_epochs = 10
lr = 1e-4 #1e-3 for nerf
gamma = .5
nb_bins = 100

model = NerfSiren(hidden_dim=128).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=lr)
scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[5, 10], gamma=gamma)



training_loss, psnr = training(model, optimizer, scheduler, tn, tf, nb_bins, 1, dataloader_warmup, device=device)
# plt.plot(training_loss)
plt.plot(psnr)
plt.show()

metrics = {
    "training_loss": training_loss,
    "psnr": psnr
}

torch.save(metrics, "training_metrics_warmup_siren.pt")

training_loss, psnr = training(model, optimizer, scheduler, tn, tf, nb_bins, nb_epochs, dataloader, device=device)
# plt.plot(training_loss)
plt.plot(psnr)
plt.show()

metrics = {
    "training_loss": training_loss,
    "psnr": psnr
}

torch.save(metrics, "training_metrics_siren.pt")

torch.save(model, 'model_siren')