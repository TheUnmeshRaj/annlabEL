from typing import Dict, Optional
from urllib.parse import quote

from compound_resolver import CompoundResolutionError, resolve_compound
from flask import Flask, jsonify, render_template, request
from predictor import load_model, predict_interaction
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

app = Flask(__name__)

# Load model at startup
DEVICE = 'cpu'
MODEL_PATH = 'gnn_model.pth'
MODEL = load_model(MODEL_PATH, DEVICE)


def _smiles_to_svg(smiles: Optional[str], size: int = 280) -> Optional[str]:
    """Render a SMILES string into a standalone SVG data URI."""
    if not smiles:
        return None

    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        rdMolDraw2D.PrepareMolForDrawing(mol)
        drawer = rdMolDraw2D.MolDraw2DSVG(size, size)
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        svg = drawer.GetDrawingText()
        return f"data:image/svg+xml;utf8,{quote(svg)}"
    except Exception:
        return None


def _compound_display_name(compound: Dict[str, str], fallback: str) -> str:
    return compound.get('display_name') or compound.get('original_input') or fallback


def _build_interaction_graph(compound_one: Dict[str, str], compound_two: Dict[str, str], probability: float) -> Dict[str, object]:
    percentage = round(probability * 100, 2)
    nodes = [
        {'id': 'drug1', 'label': _compound_display_name(compound_one, 'Compound A')},
        {'id': 'drug2', 'label': _compound_display_name(compound_two, 'Compound B')},
    ]
    edges = [
        {'source': 'drug1', 'target': 'drug2', 'weight': probability, 'percentage': percentage},
    ]
    return {'nodes': nodes, 'edges': edges}


def build_visualizations(compound_one: Dict[str, str], compound_two: Dict[str, str], probability: float) -> Dict[str, object]:
    return {
        'drug1': {'svg': _smiles_to_svg(compound_one.get('smiles'))},
        'drug2': {'svg': _smiles_to_svg(compound_two.get('smiles'))},
        'interaction_graph': _build_interaction_graph(compound_one, compound_two, probability),
    }

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.json or {}
        drug1_query = (data.get('drug1') or data.get('smiles1') or '').strip()
        drug2_query = (data.get('drug2') or data.get('smiles2') or '').strip()

        if not drug1_query or not drug2_query:
            return jsonify({'error': 'Please provide information for both drugs.'}), 400

        try:
            compound_one = resolve_compound(drug1_query)
        except CompoundResolutionError as exc:
            return jsonify({'error': f'Drug 1: {exc}'}), 400

        try:
            compound_two = resolve_compound(drug2_query)
        except CompoundResolutionError as exc:
            return jsonify({'error': f'Drug 2: {exc}'}), 400

        prediction = predict_interaction(MODEL, compound_one['smiles'], compound_two['smiles'], DEVICE)

        if prediction is None:
            return jsonify({'error': 'Failed to build molecular graphs for the supplied inputs.'}), 400

        prediction = float(prediction)

        return jsonify({
            'success': True,
            'prediction': prediction,
            'percentage': round(prediction * 100, 2),
            'compounds': {
                'drug1': compound_one,
                'drug2': compound_two,
            },
            'visualizations': build_visualizations(compound_one, compound_two, prediction),
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'model': 'loaded'})

if __name__ == '__main__':
    app.run(debug=True, port=5000)