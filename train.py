import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from timm import create_model

class RegionDataset(torch.utils.data.Dataset):
    def __init__(self, csv_path, task):
        self.rows = open(csv_path).read().strip().split("\n")[1:]
        self.task = task
        self.tf = transforms.Compose([
            transforms.Resize((224,224)),
            transforms.ToTensor()
        ])

    def __getitem__(self, idx):
        row = self.rows[idx].split(",")
        img = self.tf(Image.open(row[0]).convert("RGB"))

        if self.task == "upper":
            y = torch.tensor(int(row[-3]))  # upper_level
        elif self.task == "lower":
            y = torch.tensor(int(row[-2]))  # lower_level
        else:
            y = torch.tensor(int(row[-1]))  # revealing_level

        return img, y

    def __len__(self):
        return len(self.rows)

class Head(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.fc = nn.Linear(768, n_classes)

    def forward(self, x):
        return self.fc(x)

def train(task, train_csv, val_csv, out_dir):
    device = "cuda"
    base = create_model("vit_base_patch16_224", pretrained=True)
    base.reset_classifier(0)
    base.to(device)

    head = Head(6).to(device)
    opt = torch.optim.AdamW(list(base.parameters()) + list(head.parameters()), lr=3e-4)
    loss_fn = nn.CrossEntropyLoss()

    train_dl = DataLoader(RegionDataset(train_csv, task), batch_size=64, shuffle=True)
    val_dl   = DataLoader(RegionDataset(val_csv, task), batch_size=64)

    for epoch in range(8):
        base.train()
        for x,y in train_dl:
            x,y = x.to(device), y.to(device)
            opt.zero_grad()
            z = base(x)
            loss = loss_fn(head(z), y)
            loss.backward()
            opt.step()

        torch.save({
            "base": base.state_dict(),
            "head": head.state_dict()
        }, f"{out_dir}/{task}_epoch{epoch}.pt")

if __name__ == "__main__":
    import sys
    train(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
