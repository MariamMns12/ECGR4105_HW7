import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# -------------------------
# Config
# -------------------------

BATCH_SIZE = 128
NUM_EPOCHS = 3      # test with 3; change to 300 for final runs
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.001
DROPOUT_P = 0.3
NUM_CLASSES = 10

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using:", device)


# -------------------------
# Data
# -------------------------

transform_train = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2470, 0.2435, 0.2616),
    ),
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2470, 0.2435, 0.2616),
    ),
])

train_dataset = datasets.CIFAR10("./data", train=True, download=True, transform=transform_train)
test_dataset  = datasets.CIFAR10("./data", train=False, transform=transform_test)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
test_loader  = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)


# -------------------------
# Residual Block (unchanged)
# -------------------------

class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, dropout_p=0.0):
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_channels)
        self.relu  = nn.ReLU(inplace=True)
        self.drop  = nn.Dropout(p=dropout_p) if dropout_p > 0 else nn.Identity()

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

        self.do_shortcut_dropout = dropout_p > 0

    def forward(self, x):
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.drop(out)            # dropout here

        out = self.bn2(self.conv2(out))
        out += self.shortcut(identity)
        out = self.relu(out)

        return out


# -------------------------
# ResNet-10 with optional dropout
# -------------------------

class ResNet10(nn.Module):
    def __init__(self, dropout_p=0.0):
        super().__init__()
        self.in_channels = 64

        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(64)
        self.relu  = nn.ReLU(inplace=True)

        self.layer1 = self._make_layer(64,  2, stride=1, dropout_p=dropout_p)
        self.layer2 = self._make_layer(128, 2, stride=2, dropout_p=dropout_p)
        self.layer3 = self._make_layer(256, 2, stride=2, dropout_p=dropout_p)
        self.layer4 = self._make_layer(512, 2, stride=2, dropout_p=dropout_p)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc      = nn.Linear(512, 10)

    def _make_layer(self, out_channels, blocks, stride, dropout_p):
        layers = []
        layers.append(BasicBlock(self.in_channels, out_channels, stride, dropout_p))
        self.in_channels = out_channels
        for _ in range(blocks - 1):
            layers.append(BasicBlock(out_channels, out_channels, 1, dropout_p))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x


# -------------------------
# Train + Eval Utilities
# -------------------------

def train_epoch(model, loader, criterion, optimizer):
    model.train()
    total = 0
    total_loss = 0

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        total += imgs.size(0)

    return total_loss / total


def evaluate(model, loader, criterion):
    model.eval()
    total = 0
    total_loss = 0
    correct = 0

    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * imgs.size(0)
            total += imgs.size(0)

            _, preds = outputs.max(1)
            correct += preds.eq(labels).sum().item()

    return total_loss / total, 100 * correct / total


# -------------------------
# Run One Experiment
# -------------------------

def run_experiment(name, model):
    print(f"\n===== Running: {name} =====")
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    start = time.time()

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss = train_epoch(model, train_loader, criterion, optimizer)
        test_loss, test_acc = evaluate(model, test_loader, criterion)
        print(f"Epoch [{epoch}/{NUM_EPOCHS}] "
              f"Train: {train_loss:.4f}, Test: {test_loss:.4f}, Acc: {test_acc:.2f}%")

    elapsed = time.time() - start
    print(f"{name} time: {elapsed:.2f} sec\n")


# -------------------------
# MAIN: Run all 3 variations
# -------------------------

def main():
    # 1. Weight Decay
    model_wd = ResNet10().to(device)
    print("\n===== WEIGHT DECAY (λ=0.001) =====")
    optimizer = optim.Adam(model_wd.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    run_experiment("Weight Decay", model_wd)

    # 2. Dropout
    print("\n===== DROPOUT (p=0.3) =====")
    model_dropout = ResNet10(dropout_p=DROPOUT_P).to(device)
    run_experiment("Dropout", model_dropout)

    # 3. BatchNorm (already built in)
    print("\n===== BATCH NORMALIZATION =====")
    model_bn = ResNet10().to(device)
    run_experiment("Batch Norm", model_bn)


if __name__ == "__main__":
    main()
