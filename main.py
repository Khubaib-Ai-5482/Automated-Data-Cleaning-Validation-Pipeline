import pandas as pd
import numpy as np 
from sklearn.impute import KNNImputer
from sklearn.ensemble import IsolationForest
import torch 
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

File_path = input("Enter File Path:")
df = pd.read_csv(File_path)
print(df.head())

iso = IsolationForest(contamination=0.05, random_state=42)
outliers = iso.fit_predict(df.select_dtypes(include=np.number))
print("Outliers detected (-1 means outlier):")
print(pd.Series(outliers).value_counts())

num_cols = df.select_dtypes(include=np.number).columns

imputer = KNNImputer(n_neighbors=3)
df[num_cols] = imputer.fit_transform(df[num_cols])
x = torch.tensor(df[num_cols].values, dtype=torch.float32)

class Autoencoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 8)
        )
        self.decoder = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, input_dim)
        )
        
    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)
    
model = Autoencoder(input_dim=x.shape[1])
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

dataset = TensorDataset(x,x)
loader = DataLoader(dataset, batch_size=16, shuffle=True)

for epoch in range(50):  
    for batch_x, _ in loader:
        optimizer.zero_grad()
        output = model(batch_x)
        loss = criterion(output, batch_x)
        loss.backward()
        optimizer.step()
    if (epoch+1) % 10 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

X_pred = model(x).detach().numpy()
df[num_cols] = X_pred

print(df.head())
df.to_csv("cleaned_data.csv", index=False)
print("File saved successfully")
