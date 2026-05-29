import torch
import torch.nn as nn

class BiLSTM(nn.Module):

    def __init__(self, vocab_size):

        super(BiLSTM, self).__init__()

        self.embedding = nn.Embedding(vocab_size, 128)

        self.lstm = nn.LSTM(
            128,
            128,
            batch_first=True,
            bidirectional=True
        )

        self.fc = nn.Linear(256, 1)

    def forward(self, x):

        x = self.embedding(x)

        output, (hidden, cell) = self.lstm(x)

        hidden_cat = torch.cat((hidden[-2], hidden[-1]), dim=1)

        out = self.fc(hidden_cat)

        return torch.sigmoid(out).squeeze()