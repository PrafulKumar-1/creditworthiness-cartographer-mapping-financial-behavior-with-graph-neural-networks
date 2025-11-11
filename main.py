import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv

# Synthetic Data Generation
def generate_synthetic_data(num_nodes=100, num_edges=200):
    # Node features (e.g., income, age, credit history length)
    node_features = np.random.rand(num_nodes, 3)
    # Edge index (connections between individuals)
    edge_index = np.random.randint(0, num_nodes, size=(2, num_edges))
    # Labels (creditworthiness: 0 or 1)
    labels = np.random.randint(0, 2, size=num_nodes)

    return node_features, edge_index, labels

# Graph Neural Network Model
class GCN(torch.nn.Module):
    def __init__(self, num_node_features, hidden_channels, num_classes):
        super(GCN, self).__init__()
        torch.manual_seed(12345)
        self.conv1 = GCNConv(num_node_features, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, num_classes)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = x.relu()
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index)
        return x

# Main Script
if __name__ == '__main__':
    # Generate synthetic data
    num_nodes = 100
    node_features, edge_index, labels = generate_synthetic_data(num_nodes=num_nodes)

    # Convert to PyTorch tensors
    node_features = torch.tensor(node_features, dtype=torch.float)
    edge_index = torch.tensor(edge_index, dtype=torch.long)
    labels = torch.tensor(labels, dtype=torch.long)

    # Create a PyTorch Geometric Data object
    data = Data(x=node_features, edge_index=edge_index, y=labels)

    # Split data into training and testing sets (simple split)
    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)
    train_size = int(0.8 * num_nodes)
    train_indices = np.random.choice(num_nodes, train_size, replace=False)
    train_mask[train_indices] = True
    test_mask[~train_mask] = True

    data.train_mask = train_mask
    data.test_mask = test_mask

    # Initialize and train the GCN model
    model = GCN(num_node_features=node_features.shape[1], hidden_channels=16, num_classes=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = torch.nn.CrossEntropyLoss()

    def train():
        model.train()
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = criterion(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()
        return loss

    def test():
        model.eval()
        out = model(data.x, data.edge_index)
        pred = out.argmax(dim=1)
        test_correct = (pred[data.test_mask] == data.y[data.test_mask]).sum()
        test_acc = int(test_correct) / int(data.test_mask.sum())
        return test_acc, out

    for epoch in range(1, 101):
        loss = train()
        test_acc, output = test()
        print(f'Epoch: {epoch:03d}, Loss: {loss:.4f}, Test Acc: {test_acc:.4f}')

    # Evaluate AUC on test set
    model.eval()
    probabilities = F.softmax(output[data.test_mask], dim=1)[:, 1].detach().numpy()
    auc_score = roc_auc_score(data.y[data.test_mask].numpy(), probabilities)
    print(f'AUC Score on Test Set: {auc_score:.4f}')