import os
import pandas as pd
import joblib
from flask import Flask, request, render_template, jsonify, send_file, session
from werkzeug.utils import secure_filename
import json
import plotly.graph_objs as go
import plotly.utils
import uuid

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'outputs'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.secret_key = 'your-secret-key-here'  # Change this in production

# Create directories if they don't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)

# Store results in memory (use Redis or database in production)
results_store = {}

# Load trained models and encoders
MODEL_PATH = r"model\super_market\saved_models\trained_pipeline.pkl"
LEAKAGE_ENCODER_PATH = r"model\super_market\saved_models\leakage_encoder.pkl"
ANOMALY_ENCODER_PATH = r"model\super_market\saved_models\anomaly_encoder.pkl"

try:
    pipeline = joblib.load(MODEL_PATH)
    leakage_encoder = joblib.load(LEAKAGE_ENCODER_PATH)
    anomaly_encoder = joblib.load(ANOMALY_ENCODER_PATH)
    print("✅ Models loaded successfully!")
except Exception as e:
    print(f"❌ Error loading models: {e}")
    pipeline = None
    leakage_encoder = None
    anomaly_encoder = None

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() == 'csv'

def preprocess_data(df):
    """Preprocess the uploaded CSV data similar to the notebook logic"""
    # Create Invoice_Num_Int for sorting
    if 'Invoice_Number' in df.columns:
        df['Invoice_Num_Int'] = df['Invoice_Number'].str.replace("INV", "").astype(int)
        df = df.sort_values(by='Invoice_Num_Int').reset_index(drop=True)
        
        # Create Is_Duplicate flag
        df['Is_Duplicate'] = (
            (df['Invoice_Number'] == df['Invoice_Number'].shift(1)) | 
            (df['Invoice_Number'] == df['Invoice_Number'].shift(-1))
        ).astype(int)
    
    # Calculate actual billing amount if required columns exist
    required_cols = ['Actual_Amount', 'Tax_Amount', 'Service_Charge', 'Discount_Amount']
    if all(col in df.columns for col in required_cols):
        df["actual_billing_amnt"] = (
            df["Actual_Amount"] 
            + df["Tax_Amount"] 
            + df["Service_Charge"] 
            - df["Discount_Amount"]
        )
    
    # Remove target columns if they exist (for prediction)
    df = df.drop(columns=['Leakage_Flag', 'Anomaly_Type'], errors='ignore')
    
    # Drop identifier columns that don't help with prediction
    columns_to_drop = [
        "Invoice_Number", "Billing_Time", "Service_Category", 
        "Transaction_Type", "Store_Branch", "Cashier_ID", "Supplier_ID"
    ]
    X = df.drop(columns=columns_to_drop, errors="ignore")
    
    return X, df

def predict_leakage(X):
    """Make predictions using the trained model"""
    if pipeline is None or leakage_encoder is None or anomaly_encoder is None:
        raise Exception("Models not loaded properly")
    
    # Make predictions
    y_pred = pipeline.predict(X)
    
    # Decode predictions
    pred_df = pd.DataFrame({
        "Leakage_Flag_Pred": leakage_encoder.inverse_transform(y_pred[:, 0]),
        "Anomaly_Type_Pred": anomaly_encoder.inverse_transform(y_pred[:, 1])
    })
    
    return pred_df

def generate_visualizations(df_with_preds):
    """Generate visualizations for the results"""
    # Leakage Flag distribution
    leakage_counts = df_with_preds['Leakage_Flag_Pred'].value_counts()
    
    fig1 = go.Figure(data=[go.Pie(
        labels=leakage_counts.index,
        values=leakage_counts.values
    )])
    fig1.update_layout(title="Revenue Leakage Detection Results")
    
    # Anomaly Type distribution (only for anomalies)
    anomaly_data = df_with_preds[df_with_preds['Leakage_Flag_Pred'] == 'Anomaly']
    if not anomaly_data.empty:
        anomaly_counts = anomaly_data['Anomaly_Type_Pred'].value_counts()
        
        fig2 = go.Figure(data=[go.Bar(
            x=anomaly_counts.index,
            y=anomaly_counts.values
        )])
        fig2.update_layout(title="Types of Anomalies Detected")
    else:
        fig2 = go.Figure()
        fig2.update_layout(title="Types of Anomalies Detected")
        fig2.add_annotation(text="No anomalies detected", 
                           xref="paper", yref="paper",
                           x=0.5, y=0.5, showarrow=False)
    
    return {
        'leakage_distribution': json.dumps(fig1, cls=plotly.utils.PlotlyJSONEncoder),
        'anomaly_types': json.dumps(fig2, cls=plotly.utils.PlotlyJSONEncoder)
    }

@app.route('/')
def index():
    return render_template('upload.html')

@app.route('/results/<session_id>')
def results(session_id):
    return render_template('results.html')

@app.route('/api/results/<session_id>')
def get_results(session_id):
    if session_id in results_store:
        return jsonify(results_store[session_id])
    else:
        return jsonify({'success': False, 'error': 'Results not found or expired'}), 404

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file selected'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if file and allowed_file(file.filename):
        try:
            # Generate unique session ID
            session_id = str(uuid.uuid4())
            
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], f"{session_id}_{filename}")
            file.save(filepath)
            
            # Read and process the CSV
            df = pd.read_csv(filepath)
            
            # Preprocess the data
            X, original_df = preprocess_data(df)
            
            # Make predictions
            predictions = predict_leakage(X)
            
            # Combine original data with predictions
            df_with_preds = pd.concat([original_df.reset_index(drop=True), predictions], axis=1)
            
            # Save results with session ID
            output_filename = f"{session_id}_processed_{filename}"
            output_path = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)
            df_with_preds.to_csv(output_path, index=False)
            
            # Generate separate files for anomalies and no leakage
            no_leakage_df = df_with_preds[df_with_preds["Leakage_Flag_Pred"] == "No Leakage"]
            anomaly_df = df_with_preds[df_with_preds["Leakage_Flag_Pred"] == "Anomaly"]
            
            no_leakage_filename = f"{session_id}_no_leakage_{filename}"
            anomaly_filename = f"{session_id}_anomaly_{filename}"
            
            no_leakage_path = os.path.join(app.config['OUTPUT_FOLDER'], no_leakage_filename)
            anomaly_path = os.path.join(app.config['OUTPUT_FOLDER'], anomaly_filename)
            
            no_leakage_df.to_csv(no_leakage_path, index=False)
            anomaly_df.to_csv(anomaly_path, index=False)
            
            # Generate visualizations
            visualizations = generate_visualizations(df_with_preds)
            
            # Calculate summary statistics
            total_records = len(df_with_preds)
            anomaly_count = len(anomaly_df)
            no_leakage_count = len(no_leakage_df)
            
            results = {
                'success': True,
                'message': 'File processed successfully!',
                'summary': {
                    'total_records': total_records,
                    'anomaly_count': anomaly_count,
                    'no_leakage_count': no_leakage_count,
                    'anomaly_percentage': round((anomaly_count / total_records) * 100, 2)
                },
                'visualizations': visualizations,
                'download_links': {
                    'all_results': output_filename,
                    'anomalies_only': anomaly_filename,
                    'no_leakage_only': no_leakage_filename
                }
            }
            
            # Store results for the session
            results_store[session_id] = results
            
            return jsonify({'success': True, 'session_id': session_id})
            
        except Exception as e:
            return jsonify({'error': f'Error processing file: {str(e)}'}), 500
    
    return jsonify({'error': 'Invalid file format. Please upload a CSV file.'}), 400

@app.route('/download/<filename>')
def download_file(filename):
    try:
        return send_file(
            os.path.join(app.config['OUTPUT_FOLDER'], filename),
            as_attachment=True,
            download_name=filename
        )
    except Exception as e:
        return jsonify({'error': f'File not found: {str(e)}'}), 404

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
