import torch
import torch.nn as nn
import torch.nn.functional as F


class LiLSTM(nn.Module):
    """Li-LSTM：基于 LSTM 进行改进"""

    def __init__(self, input_dim, hidden_dim, num_layers, output_dim, dropout=0.2):
        super(LiLSTM, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fc2 = nn.Linear(hidden_dim // 2, output_dim)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        x = F.relu(self.fc1(lstm_out[:, -1, :]))  # 取最后一个时间步的隐藏状态
        return self.fc2(x)


# 示例
input_dim = 10
hidden_dim = 64
num_layers = 2
output_dim = 1
batch_size = 32
seq_len = 20

li_lstm_model = LiLSTM(input_dim, hidden_dim, num_layers, output_dim)
test_input = torch.randn(batch_size, seq_len, input_dim)
output = li_lstm_model(test_input)
print(output.shape)  # (batch_size, output_dim)
