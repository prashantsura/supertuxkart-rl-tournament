import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import pickle

# Load data from the .pkl file
with open('state.pkl', 'rb') as f:
    data = pickle.load(f)

# Define the model using the parameters from the .pkl file
class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()
        self.backbone = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU()
        )
        self.a = nn.Linear(128, 1)
        self.b = nn.Linear(128, 3)
        self.c = nn.Linear(128, 2)

    def forward(self, x):
        x = self.backbone(x)
        a = self.a(x)
        b = self.b(x)
        c = self.c(x)
        return a, b, c

# Instantiate the model
model = Model()

# Define loss function and optimizer
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Extract data from the loaded file and convert it to tensors
inputs = torch.tensor(data['pstate'], dtype=torch.float32)
targets_a = torch.tensor(data['soccer_state'], dtype=torch.float32)
targets_b = torch.tensor(data['opponent_state'], dtype=torch.float32)
targets_c = torch.tensor(data['team_id'], dtype=torch.float32)

num_epochs = 10

# Train the model using the loaded data
for epoch in range(num_epochs):
    # Forward pass
    outputs_a, outputs_b, outputs_c = model(inputs)
    
    # Compute the loss
    loss_a = criterion(outputs_a, targets_a)
    loss_b = criterion(outputs_b, targets_b)
    loss_c = criterion(outputs_c, targets_c)
    total_loss = loss_a + loss_b + loss_c
    
    # Backward pass and optimization
    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()

    # Print progress
    if (epoch+1) % 10 == 0:
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {total_loss.item()}')

# Save the trained model
torch.save(model.state_dict(), 'state.th')
