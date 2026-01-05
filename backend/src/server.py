from compound_resolver import CompoundResolutionError, resolve_compound
from flask import Flask, jsonify, render_template, request
from predictor import load_model, predict_interaction

app = Flask(__name__)

# Load model at startup
DEVICE = 'cpu'
MODEL_PATH = 'gnn_model (1).pth'
MODEL = load_model(MODEL_PATH, DEVICE)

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
            }
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'model': 'loaded'})

if __name__ == '__main__':
    app.run(debug=True, port=5000)