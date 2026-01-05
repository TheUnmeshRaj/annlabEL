# Drug Interaction Prediction Project

## Overview
This project aims to predict drug interactions using a graph neural network (GNN) model. The model is trained on drug pairs represented in SMILES format, allowing for the analysis of molecular structures and their interactions.

## Project Structure
```
drug-interaction-project
├── notebooks
│   ├── drug-interaction-aiml.ipynb  # Main notebook for data processing and model training
│   └── mode.ipynb                    # Notebook for making predictions using the trained model
├── data
│   ├── train.csv                      # Training data with drug pairs and interaction labels
│   └── test.csv                       # Test data for evaluating model performance
├── src
│   ├── app.py                         # Main application file for loading the model and making predictions
│   └── utils.py                       # Utility functions for data processing and model handling
├── requirements.txt                   # List of dependencies required for the project
└── README.md                          # Documentation for the project
```

## Setup Instructions
1. Clone the repository or download the project files.
2. Navigate to the project directory.
3. Install the required dependencies using the following command:
   ```
   pip install -r requirements.txt
   ```

## Usage
- To train the model, open and run the `notebooks/drug-interaction-aiml.ipynb` notebook. This notebook contains all the necessary code for data processing, model training, and evaluation.
- To make predictions on new data, use the `notebooks/mode.ipynb` notebook. Ensure that the trained model is loaded correctly to perform predictions.

## Dependencies
The project requires the following libraries:
- PyTorch
- RDKit
- Torch Geometric
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- TQDM

## License
This project is licensed under the MIT License. See the LICENSE file for more details.