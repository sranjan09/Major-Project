import torch
import torch.nn as nn

class CNN_LSTM(nn.Module):
    def __init__(self):
        super(CNN_LSTM,self).__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(3,16,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16,32,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.lstm = nn.LSTM(32*28*28,128,batch_first=True)
        self.fc = nn.Linear(128,2)

    def forward(self,x):
        b,t,c,h,w = x.size()
        x = x.reshape(b*t, c, h, w)
        x = self.cnn(x)
        x = x.reshape(b, t, -1)
        x,_ = self.lstm(x)
        x = self.fc(x[:,-1,:])
        return x
