import torch
from torch.utils.data import Dataset, DataLoader
from collections import Counter
import pandas as pd
import re
from sklearn.model_selection import train_test_split

# =====================
# 参数
# =====================

MAX_VOCAB_SIZE = 20000
MAX_LEN = 200
BATCH_SIZE = 64

# =====================
# 读取IMDb数据
# =====================

df = pd.read_csv('IMDB Dataset.csv')

texts = df['review'].tolist()

labels = [
    1 if s == 'positive' else 0
    for s in df['sentiment']
]

# =====================
# tokenizer
# =====================

def tokenizer(text):

    text = text.lower()

    text = re.sub(r'[^a-zA-Z0-9 ]', '', text)

    return text.split()

# =====================
# 建词表
# =====================

counter = Counter()

for text in texts:

    counter.update(tokenizer(text))

vocab = {
    "<PAD>": 0,
    "<UNK>": 1
}

for word, freq in counter.most_common(MAX_VOCAB_SIZE - 2):

    vocab[word] = len(vocab)

# =====================
# 文本转ID
# =====================

def encode_text(text):

    tokens = tokenizer(text)

    ids = [vocab.get(token, 1) for token in tokens]

    ids = ids[:MAX_LEN]

    while len(ids) < MAX_LEN:

        ids.append(0)

    return torch.tensor(ids)

# =====================
# Dataset
# =====================

class SentimentDataset(Dataset):

    def __init__(self, texts, labels):

        self.texts = texts

        self.labels = labels

    def __len__(self):

        return len(self.texts)

    def __getitem__(self, idx):

        text = encode_text(self.texts[idx])

        label = torch.tensor(
            self.labels[idx],
            dtype=torch.float32
        )

        return text, label

# =====================
# 划分数据
# =====================

train_texts, test_texts, train_labels, test_labels = train_test_split(
    texts,
    labels,
    test_size=0.2,
    random_state=42
)

# =====================
# DataLoader
# =====================

train_dataset = SentimentDataset(
    train_texts,
    train_labels
)

test_dataset = SentimentDataset(
    test_texts,
    test_labels
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE
)