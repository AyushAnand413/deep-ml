import torch
import torch.nn as nn

class DeepNetwork(nn.Module):
    '''
    A very deep network that trains poorly!
    
    This 30-layer network achieves only ~20% accuracy due to:
    - Vanishing gradients
    - No skip connections
    - No normalization
    - Poor gradient flow
    
    Your task: Fix this network to achieve 90%+ accuracy while keeping ≥30 layers!
    
    You can:
    - Add skip/residual connections (ResNet style)
    - Add dense connections (DenseNet style)
    - Add batch normalization or layer normalization
    - Change activation functions
    - Reorganize the architecture
    - Add any architectural improvements you know
    
    You CANNOT:
    - Reduce the number of layers below 30
    '''
    #the problem is vanisihing gradients to fix it we can use residual connection and apply normalization
    
    def __init__(self, input_size=784, hidden_size=128, num_classes=10):
        super().__init__()
        
        # Input projection
        self.input_layer = nn.Linear(input_size, hidden_size)
        
        # 30 hidden layers (this is the deep part that needs fixing!)
        self.layers = nn.ModuleList([
            nn.Linear(hidden_size, hidden_size) for _ in range(30)
        ])
        #we need normalized layers 
        self.norms = nn.ModuleList([
            nn.LayerNorm(hidden_size) for _ in range(30)
        ])
        self.final_norm = nn.LayerNorm(hidden_size)
        # Output layer
        self.output_layer = nn.Linear(hidden_size, num_classes)
        
        # Activation
        self.activation = nn.ReLU()
    
    def forward(self, x):
        # Flatten input
        x = x.view(x.size(0), -1)
        
        # Input projection
        x = self.activation(self.input_layer(x))
        
        # Pass through 30 layers (problematic without skip connections!)
        for layer,norm in zip(self.layers, self.norms):
            residual = x

            x = norm(x)
            x = layer(x)
            x = self.activation(x)
            x = residual+x
        
        # Output
        x = self.final_norm(x)
        x = self.output_layer(x)
        
        return x
