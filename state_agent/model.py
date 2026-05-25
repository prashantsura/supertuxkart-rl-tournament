import torch
from os import path

# Load the TorchScript module
module = torch.jit.load(path.join(path.dirname(path.abspath(__file__)), 'image_jurgen_agent.pt'))

# Print the names and shapes of the parameters
for name, param in module.named_parameters():
    print(name, param.shape)