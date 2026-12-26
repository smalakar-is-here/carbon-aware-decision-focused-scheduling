import torch
from torch import nn
class CarbonLSTM(nn.Module):
    def __init__(self,input_dim,hidden_dim,horizon,regions):
        super().__init__(); self.lstm=nn.LSTM(input_dim,hidden_dim,batch_first=True); self.head=nn.Linear(hidden_dim,horizon*regions); self.horizon=horizon; self.regions=regions
    def forward(self,x):
        y,_=self.lstm(x); return self.head(y[:,-1]).reshape(-1,self.horizon,self.regions)
