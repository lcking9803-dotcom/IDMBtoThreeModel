import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from data_utils import train_loader, test_loader, vocab

from textcnn import TextCNN
from lstm_model import LSTMModel
from bilstm_model import BiLSTM
from transformer_model import TransformerModel
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 选择模型

model_name = 'transformer'

if model_name == 'textcnn':
    model = TextCNN(len(vocab))

elif model_name == 'lstm':
    model = LSTMModel(len(vocab))

elif model_name == 'bilstm':
    model = BiLSTM(len(vocab))

else:
    model = TransformerModel(len(vocab))

model = model.to(device)

criterion = nn.BCELoss()

optimizer = optim.Adam(model.parameters(), lr=0.001)

EPOCHS = 10

loss_list = []
acc_list = []

for epoch in range(EPOCHS):
    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for texts, labels in train_loader:
        texts = texts.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(texts)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

        predicted = (outputs >= 0.5).float()

        correct += (predicted == labels).sum().item()

        total += labels.size(0)

    epoch_loss = total_loss / len(train_loader)
    epoch_acc = correct / total

    loss_list.append(epoch_loss)
    acc_list.append(epoch_acc)

    print(f'Epoch {epoch + 1}')
    print(f'Loss: {epoch_loss:.4f}')
    print(f'Accuracy: {epoch_acc:.4f}')
    print('----------------------')

# 测试
model.eval()

correct = 0

total = 0

with torch.no_grad():

    for texts, labels in test_loader:

        texts = texts.to(device)
        labels = labels.to(device)

        outputs = model(texts)

        predicted = (outputs >= 0.5).float()

        correct += (predicted == labels).sum().item()

        total += labels.size(0)

print('Test Accuracy:', correct / total)

# 绘图

plt.figure(figsize=(10,4))

plt.subplot(1,2,1)
plt.plot(loss_list)
plt.title('Loss')

plt.subplot(1,2,2)
plt.plot(acc_list)
plt.title('Accuracy')

plt.show()