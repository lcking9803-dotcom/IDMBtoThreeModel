import torch
import torch.nn as nn

class TransformerModel(nn.Module):

    def __init__(self, vocab_size):

        super(TransformerModel, self).__init__()

        self.embedding = nn.Embedding(vocab_size, 128)

        # 位置编码
        self.pos_embedding = nn.Embedding(200, 128)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=128,
            nhead=4,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2
        )

        self.fc = nn.Linear(128, 1)

        self.dropout = nn.Dropout(0.3)

    def forward(self, x):

        # x shape:
        # [batch_size, seq_len]

        seq_len = x.size(1)

        # 位置索引
        positions = torch.arange(
            0,
            seq_len,
            device=x.device
        ).unsqueeze(0)

        # embedding
        x = self.embedding(x)

        # 加位置编码
        x = x + self.pos_embedding(positions)

        # Transformer
        x = self.transformer(x)

        # 平均池化
        x = x.mean(dim=1)

        x = self.dropout(x)

        out = self.fc(x)

        return torch.sigmoid(out).squeeze()