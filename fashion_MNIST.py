# -*- coding: utf-8 -*-
"""
基于 CNN 的 Fashion-MNIST 图像分类
PyTorch 实现（CPU 版）
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

# ----------------------------
# 1. 配置设备（使用 CPU）
# ----------------------------
device = torch.device('cpu')
print(f"Using device: {device}")

# ----------------------------
# 2. 数据预处理与加载
# ----------------------------
transform = transforms.Compose([
    transforms.ToTensor(),               # 转为 Tensor，自动将 [0,255] -> [0,1]
    transforms.Normalize((0.5,), (0.5,)) # 归一化到 [-1, 1]：(x - mean) / std
])

# 加载训练集和测试集
trainset = torchvision.datasets.FashionMNIST(
    root='./data', train=True, download=True, transform=transform)
testset = torchvision.datasets.FashionMNIST(
    root='./data', train=False, download=True, transform=transform)

# 创建 DataLoader
batch_size = 64
trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True)
testloader = DataLoader(testset, batch_size=batch_size, shuffle=False)

# 类别标签（用于可视化）
classes = ('T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
           'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot')

# ----------------------------
# 3. 构建 CNN 模型
# ----------------------------
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)   # 输入1通道，输出32通道
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))  # [B, 32, 14, 14]
        x = self.pool(self.relu(self.conv2(x)))  # [B, 64, 7, 7]
        x = torch.flatten(x, 1)                  # [B, 64*7*7]
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

model = CNN().to(device)
print(model)

# ----------------------------
# 4. 编译模型（损失函数 + 优化器）
# ----------------------------
criterion = nn.CrossEntropyLoss()  # 标签为整数，无需 One-Hot
optimizer = optim.Adam(model.parameters(), lr=0.001)

# ----------------------------
# 5. 训练模型
# ----------------------------
num_epochs = 10
train_losses = []
train_accuracies = []

print("\n开始训练...\n")
for epoch in range(num_epochs):
    running_loss = 0.0
    correct = 0
    total = 0

    model.train()
    for images, labels in trainloader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / len(trainloader)
    epoch_acc = 100 * correct / total
    train_losses.append(epoch_loss)
    train_accuracies.append(epoch_acc)

    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.2f}%')

print('\n训练完成！')

# ----------------------------
# 6. 模型评估（测试集）
# ----------------------------
model.eval()
correct = 0
total = 0
with torch.no_grad():
    for images, labels in testloader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

test_acc = 100 * correct / total
print(f'\n测试集准确率: {test_acc:.2f}%')

# ----------------------------
# 7. 可视化部分预测结果
# ----------------------------
def imshow(img, title):
    img = img / 2 + 0.5  # 反归一化 [-1,1] -> [0,1]
    npimg = img.numpy()
    plt.imshow(np.transpose(npimg, (1, 2, 0)), cmap='gray')
    plt.title(title)
    plt.axis('off')

# 获取一批测试图像
dataiter = iter(testloader)
images, labels = next(dataiter)
images, labels = images.to(device), labels.to(device)

# 预测
outputs = model(images)
_, predicted = torch.max(outputs, 1)

# 显示前 8 张图像
fig = plt.figure(figsize=(12, 4))
for i in range(8):
    ax = fig.add_subplot(2, 4, i+1)
    img = images[i].cpu()
    img = img / 2 + 0.5  # 反归一化
    npimg = img.numpy()
    ax.imshow(np.transpose(npimg, (1, 2, 0)), cmap='gray')
    pred_label = classes[predicted[i]]
    true_label = classes[labels[i]]
    color = 'green' if pred_label == true_label else 'red'
    ax.set_title(f'True: {true_label}\nPred: {pred_label}', color=color)
    ax.axis('off')
plt.tight_layout()
plt.show()

# ----------------------------
# 8. （可选）绘制训练曲线
# ----------------------------
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(train_losses, label='Training Loss')
plt.title('Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(train_accuracies, label='Training Accuracy', color='orange')
plt.title('Training Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.legend()

plt.tight_layout()
plt.show()