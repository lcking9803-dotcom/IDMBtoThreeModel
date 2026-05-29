import torch
import torch.nn as nn

class TextCNN(nn.Module):

    def __init__(self, vocab_size):

        super(TextCNN, self).__init__()

        self.embedding = nn.Embedding(vocab_size, 128)

        self.convs = nn.ModuleList([
            nn.Conv2d(1, 100, (k, 128))
            for k in [3, 4, 5]
        ])

        self.dropout = nn.Dropout(0.5)

        self.fc = nn.Linear(300, 1)

    def forward(self, x):

        x = self.embedding(x)

        x = x.unsqueeze(1)

        convs = [torch.relu(conv(x)).squeeze(3) for conv in self.convs]

        pools = [torch.max(conv, dim=2)[0] for conv in convs]

        out = torch.cat(pools, dim=1)

        out = self.dropout(out)

        out = self.fc(out)

        return torch.sigmoid(out).squeeze()