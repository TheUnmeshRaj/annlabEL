import torch

from model import InteractionPredictor
from utils import mol_to_graph_data_obj


def load_model(model_path, device):
    model = InteractionPredictor(hidden_channels=128)
    checkpoint = torch.load(model_path, map_location=torch.device(device), weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    return model


def predict_interaction(model, smiles1, smiles2, device):
    """Predict drug-drug interaction probability"""
    data1 = mol_to_graph_data_obj(smiles1)
    data2 = mol_to_graph_data_obj(smiles2)

    if data1 is None or data2 is None:
        return None

    data1 = data1.to(device)
    data2 = data2.to(device)

    with torch.no_grad():
        output = model(data1, data2)
        prediction = torch.sigmoid(output).item()
    
    return prediction
