import torchvision
import torch
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

def load_data():
    import ssl
    ssl._create_default_https_context = ssl._create_unverified_context

    cifra10_dataset = torchvision.datasets.CIFAR10(root='./data',train=True,download=True)

    data_loader = torch.utils.data.DataLoader(cifra10_dataset, batch_size=32, shuffle=True)

def load():
    transform = transforms.ToTensor()
    dataset = torchvision.datasets.CIFAR10(
        root='./data',
        train=True,
        download=False,
        transform=transform
    )
    data_loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)
    return data_loader

data = load()

# we have to normalize the data, to make the training process more efficient and stable.
# but first to split data into training and validation sets, we can use the random_split function from torch.utils.data.
# to avoid data leakage, we will use the same random seed for both training and validation sets.
train_size = int(0.8 * len(data.dataset))
val_size = len(data.dataset) - train_size
train_data, val_data = torch.utils.data.random_split(data.dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42))

# now we can create data loaders for both training and validation sets.
train_loader = torch.utils.data.DataLoader(train_data, batch_size=32, shuffle=True)
val_loader = torch.utils.data.DataLoader(val_data, batch_size=32, shuffle=False)

# normalize the data
# we can use the mean and standard deviation of the CIFAR-10 dataset to normalize the
# data. the mean and standard deviation are calculated from the training set.
mean = [0.4914, 0.4822, 0.4465]
std = [0.2023, 0.1994, 0.2010]
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])
print(transform)

# now we can apply the transform to the training and validation sets.
train_data.dataset.transform = transform
val_data.dataset.transform = transform

# try to augment the data
augment_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

train_data.dataset.transform = augment_transform

# now create a simple CNN model for image classification.
import torch.nn as nn
import torch.nn.functional as F
class SimpleCNN(nn.Module):
    def __init__(self, num_classe):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.pool= nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # flattening layer
        self.affine = nn.Linear(64 * 8 * 8, num_classe)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(x)

        x = F.relu(self.conv2(x))
        x = self.pool(x)

        x = x.reshape(x.shape[0], -1)  # Flatten the feature maps into a 1D vector
        x = self.affine(x)  # Apply the fully connected layer to get class scores
        return x


model = SimpleCNN(10)
# now we can define the loss function and the optimizer.
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
# now we can train the model.
from tqdm import tqdm

train_losses = []
train_accuracies = []
val_losses = []
val_accuracies = []
num_epochs = 10
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    train_losses.append(epoch_loss)
    train_accuracies.append(epoch_acc)

    # Validation phase
    model.eval()
    val_running_loss = 0.0
    val_correct = 0
    val_total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            val_total += labels.size(0)
            val_correct += predicted.eq(labels).sum().item()
    val_epoch_loss = val_running_loss / val_total
    val_epoch_acc = val_correct / val_total
    val_losses.append(val_epoch_loss)
    val_accuracies.append(val_epoch_acc)

# Plot accuracy after training
plt.figure(figsize=(10,5))
plt.plot(train_accuracies, label='Train Accuracy')
plt.plot(val_accuracies, label='Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Accuracy per Epoch')
plt.legend()
plt.show()
