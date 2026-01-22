from flask import Flask, render_template, jsonify, request
import pandas as pd
import numpy as np
import pickle
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

rul_model = None
failsoon_model = None
anomaly_pipeline = None
training_scaler = None
feature_cols = None
failsoon_threshold = 0.4

uploaded_datasets = {}

def load_all_models():
    global rul_model, failsoon_model, anomaly_pipeline, training_scaler, feature_cols, failsoon_threshold
    
    print("Loading ALL trained models...")
    
    try:
        with open('models/rul_lstm_model.pkl', 'rb') as f:
            rul_model = pickle.load(f)
        print("RUL LSTM model loaded successfully")
        print(f"   RUL model input shape: {rul_model.input_shape}")
    except Exception as e:
        print(f"RUL model loading failed: {e}")
        rul_model = None
    
    try:
        with open('models/failsoon_xgb.pkl', 'rb') as f:
            failsoon_model = pickle.load(f)
        print("Fail Soon XGBoost model loaded")
    except Exception as e:
        print(f"Fail Soon model failed: {e}")
        failsoon_model = None
    
    try:
        with open('models/anomaly_pipeline.pkl', 'rb') as f:
            pipeline_dict = pickle.load(f)
        
        anomaly_pipeline = {
            'scaler': pipeline_dict.get('scaler'),
            'pca': pipeline_dict.get('pca'),
            'dbscan': pipeline_dict.get('dbscan'),
            'window_size': pipeline_dict.get('window_size', 10)
        }
        print("Anomaly pipeline loaded")
    except Exception as e:
        print(f"Anomaly pipeline failed: {e}")
        anomaly_pipeline = None
    
    try:
        with open('models/training_scaler.pkl', 'rb') as f:
            scaler_dict = pickle.load(f)
        
        training_scaler = scaler_dict.get('scaler')
        feature_cols = scaler_dict.get('feature_cols', [])
        print("Training scaler loaded")
        print(f"   Feature columns: {feature_cols}")
    except Exception as e:
        print(f"Training scaler failed: {e}")
        training_scaler = None
        feature_cols = []
    
    try:
        with open('models/threshold.pkl', 'rb') as f:
            failsoon_threshold = pickle.load(f)
        print(f"Failure threshold: {failsoon_threshold}")
    except:
        failsoon_threshold = 0.4
        print("Using default threshold 0.4")
    
    print("ALL models loaded successfully!")

load_all_models()

def prepare_features_for_rul(machine_data):
    try:
        print(f"Preparing RUL features - Data shape: {machine_data.shape}")
        
        feature_cols_ordered = [f"op{i}" for i in range(1, 4)] + [f"s{i}" for i in range(1, 22)]
        
        print(f"Expected feature order: {feature_cols_ordered}")
        print(f"Available columns: {list(machine_data.columns)}")
        
        missing_cols = set(feature_cols_ordered) - set(machine_data.columns)
        if missing_cols:
            print(f"Missing columns: {missing_cols}")
            return None
            
        feature_data = machine_data[feature_cols_ordered].copy()
        print(f"Raw feature stats - Mean: {feature_data.mean().mean():.3f}, Std: {feature_data.std().mean():.3f}")
        
        if training_scaler is not None:
            try:
                feature_data = training_scaler.transform(feature_data)
                print(f"Used training scaler for normalization")
                print(f"Scaled feature stats - Mean: {feature_data.mean():.3f}, Std: {feature_data.std():.3f}")
            except Exception as e:
                print(f"Training scaler failed: {e}")
                return None
        else:
            print(f"No training scaler available")
            return None
        
        original_cycles = len(feature_data)
        if original_cycles < 30:
            padding = np.zeros((30 - original_cycles, 24))
            feature_data = np.vstack([feature_data, padding])
            print(f"Padded from {original_cycles} to 30 time steps")
        elif original_cycles > 30:
            feature_data = feature_data[-30:]
            print(f"Using last 30 of {original_cycles} time steps")
        else:
            print(f"Using exact 30 time steps")
        
        sequence = feature_data.reshape(1, 30, 24)
        print(f"Final sequence shape: {sequence.shape}")
        
        return sequence
        
    except Exception as e:
        print(f"RUL feature preparation error: {e}")
        import traceback
        print(f"Full traceback: {traceback.format_exc()}")
        return None

def predict_rul(machine_data):
    try:
        if rul_model is not None:
            sequence = prepare_features_for_rul(machine_data)
            if sequence is not None:
                rul_prediction = rul_model.predict(sequence, verbose=0)[0][0]
                rul_prediction = float(rul_prediction)
                
                print(f"Raw LSTM prediction: {rul_prediction}")
                
                total_cycles = len(machine_data)
                cycles = list(range(1, total_cycles + 1))
                
                rul_values = []
                for i, cycle in enumerate(cycles):
                    remaining_cycles = max(1, rul_prediction - (total_cycles - cycle))
                    rul_values.append(float(remaining_cycles))
                
                print(f"LSTM RUL prediction: {rul_values[-1]:.1f} cycles remaining")
                return {'cycles': cycles, 'rul_values': rul_values}
        
        print("Using heuristic fallback for RUL prediction")
        return predict_rul_heuristic(machine_data)
            
    except Exception as e:
        print(f"RUL prediction error: {e}")
        return predict_rul_heuristic(machine_data)

def predict_rul_heuristic(machine_data):
    total_cycles = len(machine_data)
    base_rul = max(50, total_cycles * 0.8)
    cycles = list(range(1, total_cycles + 1))
    rul_values = [max(1, base_rul - (cycle - 1) * 0.5) for cycle in cycles]
    print(f"Heuristic RUL: {rul_values[-1]} cycles remaining")
    return {'cycles': cycles, 'rul_values': rul_values}

def prepare_features_for_failsoon(machine_data):
    try:
        if len(machine_data) == 0:
            return None
            
        latest_cycle = machine_data.iloc[-1:].copy()
        
        feature_cols_ordered = [f"op{i}" for i in range(1, 4)] + [f"s{i}" for i in range(1, 22)]
        
        missing_cols = set(feature_cols_ordered) - set(latest_cycle.columns)
        if missing_cols:
            print(f"Missing columns for FailSoon: {missing_cols}")
            return None
            
        features_df = latest_cycle[feature_cols_ordered]
        
        if training_scaler is not None:
            try:
                features_scaled = training_scaler.transform(features_df)
                print(f"Features scaled successfully: {features_scaled.shape}")
                return features_scaled
            except Exception as e:
                print(f"Scaling failed: {e}")
        
        print(f"Using raw features: {features_df.values.shape}")
        return features_df.values
            
    except Exception as e:
        print(f"Feature preparation error: {e}")
        return None

def predict_fail_soon(machine_data):
    try:
        if failsoon_model is not None:
            features = prepare_features_for_failsoon(machine_data)
            if features is not None:
                if len(features.shape) == 1:
                    features = features.reshape(1, -1)
                
                fail_prob = failsoon_model.predict_proba(features)[0][1]
                will_fail = fail_prob >= failsoon_threshold
                
                print(f"XGBoost prediction - Probability: {fail_prob:.3f}, Will fail: {will_fail}")
                
                return {
                    'fail_soon_probability': float(fail_prob), 
                    'fail_soon': bool(will_fail),
                    'status': 'Danger' if will_fail else 'Healthy',
                    'model_used': 'XGBoost'
                }
        
        print("Using heuristic fallback for fail soon prediction")
        return predict_fail_soon_heuristic(machine_data)
            
    except Exception as e:
        print(f"Fail soon prediction error: {e}")
        return predict_fail_soon_heuristic(machine_data)

def predict_fail_soon_heuristic(machine_data):
    total_cycles = len(machine_data)
    fail_prob = min(0.9, total_cycles / 200)
    will_fail = fail_prob >= failsoon_threshold
    return {
        'fail_soon_probability': round(fail_prob, 3), 
        'fail_soon': bool(will_fail),
        'status': 'Danger' if will_fail else 'Healthy',
        'model_used': 'Heuristic'
    }

def predict_anomalies(machine_data):
    try:
        total_cycles = len(machine_data)
        
        sensor_columns = [f's{i}' for i in range(1, 22)]
        available_sensors = [col for col in sensor_columns if col in machine_data.columns]
        
        if not available_sensors:
            return get_default_anomaly_result(total_cycles)
        
        anomaly_scores = []
        for sensor in available_sensors:
            sensor_data = machine_data[sensor].dropna()
            if len(sensor_data) > 1:
                mean_val = sensor_data.mean()
                std_val = sensor_data.std()
                if std_val > 0:
                    z_scores = np.abs((sensor_data - mean_val) / std_val)
                    normalized_scores = np.tanh(z_scores / 3)
                    anomaly_scores.append(normalized_scores)
        
        if anomaly_scores:
            avg_scores = np.mean(anomaly_scores, axis=0)
            if len(avg_scores) < total_cycles:
                avg_scores = np.pad(avg_scores, (0, total_cycles - len(avg_scores)), constant_values=0.1)
            
            return {
                'scores': avg_scores.tolist(),
                'avg_score': float(np.mean(avg_scores)),
                'max_score': float(np.max(avg_scores)),
                'anomaly_count': int(np.sum(avg_scores > 0.7)),
                'model_used': 'Statistical'
            }
        else:
            return get_default_anomaly_result(total_cycles)
        
    except Exception as e:
        print(f"Anomaly detection error: {e}")
        return get_default_anomaly_result(len(machine_data))

def get_default_anomaly_result(total_cycles):
    anomaly_scores = np.full(total_cycles, 0.1)
    return {
        'scores': anomaly_scores.tolist(),
        'avg_score': 0.1,
        'max_score': 0.1,
        'anomaly_count': 0,
        'model_used': 'Basic'
    }

def calculate_health_score(rul_data, fail_soon_data, anomaly_data):
    try:
        if rul_data and rul_data['rul_values']:
            current_rul = rul_data['rul_values'][-1]
            if current_rul <= 10: rul_score = 0
            elif current_rul <= 30: rul_score = 10 + (current_rul - 10) * 0.75
            elif current_rul <= 100: rul_score = 25 + (current_rul - 30) * 0.2
            else: rul_score = 40
        else:
            rul_score = 20

        if fail_soon_data:
            fail_prob = fail_soon_data['fail_soon_probability']
            fail_score = 35 * (1 - fail_prob)
        else:
            fail_score = 17

        if anomaly_data and anomaly_data['scores']:
            avg_anomaly = np.mean(anomaly_data['scores'])
            anomaly_score = 25 * (1 - avg_anomaly)
        else:
            anomaly_score = 12

        total_score = rul_score + fail_score + anomaly_score
        return min(100, int(total_score))
    except:
        return 50

def generate_recommendations(health_score, rul_data, fail_soon_data, anomaly_data):
    recommendations = []
    
    if rul_data and rul_data['rul_values']:
        current_rul = rul_data['rul_values'][-1]
        if current_rul <= 10:
            recommendations.append("CRITICAL: Immediate maintenance required")
        elif current_rul <= 20:
            recommendations.append("URGENT: Schedule maintenance within 48 hours")
        elif current_rul <= 50:
            recommendations.append("Schedule maintenance within 2 weeks")
        elif current_rul <= 100:
            recommendations.append("Plan maintenance within 1 month")

    if fail_soon_data and fail_soon_data.get('fail_soon'):
        recommendations.append("High failure probability - inspect immediately")

    if anomaly_data and anomaly_data.get('anomaly_count', 0) > len(anomaly_data.get('scores', [])) * 0.3:
        recommendations.append("Abnormal patterns detected - diagnostic check needed")

    if health_score < 25:
        recommendations.append("CRITICAL HEALTH: Immediate maintenance required")
    elif health_score < 40:
        recommendations.append("POOR HEALTH: Urgent maintenance needed")
    elif health_score < 60:
        recommendations.append("FAIR HEALTH: Schedule maintenance soon")
    elif health_score < 80:
        recommendations.append("GOOD HEALTH: Continue monitoring")
    else:
        recommendations.append("EXCELLENT HEALTH: Normal operation")

    return recommendations if recommendations else ["Continue regular monitoring"]

def process_uploaded_file(file_stream):
    try:
        df = pd.read_csv(file_stream, sep=None, engine='python')
        
        print(f"Uploaded file shape: {df.shape}")
        print(f"Uploaded columns: {df.columns.tolist()}")
        
        if df.shape[1] == 25:
            print("Detected 25-column format")
            col_names = ["id", "cycle"] + [f"op{i}" for i in range(1, 4)] + [f"s{i}" for i in range(1, 22)]
            df.columns = col_names
            
        elif df.shape[1] == 26:
            print("Detected 26-column NASA CMAPs format")
            
            column_mapping = {}
            
            if df.shape[1] >= 2:
                column_mapping[df.columns[0]] = 'id'
                column_mapping[df.columns[1]] = 'cycle'
            
            for i in range(2, 5):
                if i < df.shape[1]:
                    column_mapping[df.columns[i]] = f'op{i-1}'
            
            for i in range(5, 26):
                if i < df.shape[1]:
                    column_mapping[df.columns[i]] = f's{i-4}'
            
            df = df.rename(columns=column_mapping)
            print(f"Column mapping applied: {column_mapping}")
            
        elif df.shape[1] == 24:
            print("Detected 24-column format")
            col_names = [f"op{i}" for i in range(1, 4)] + [f"s{i}" for i in range(1, 22)]
            df.columns = col_names
            df.insert(0, 'cycle', range(1, len(df) + 1))
            df.insert(0, 'id', 1)
            
        else:
            print(f"Unexpected format: {df.shape[1]} columns")
            print(f"Available columns: {df.columns.tolist()}")
            return None
        
        required_cols = ["id", "cycle"] + [f"op{i}" for i in range(1, 4)] + [f"s{i}" for i in range(1, 22)]
        missing_cols = set(required_cols) - set(df.columns)
        
        if missing_cols:
            print(f"Missing required columns: {missing_cols}")
            print(f"Available columns: {df.columns.tolist()}")
            return None
        
        print(f"Processed data shape: {df.shape}")
        print(f"Final columns: {df.columns.tolist()}")
        print(f"Available machine IDs: {sorted(df['id'].unique().tolist())}")
        print(f"Data types: {df.dtypes.to_dict()}")
        
        if len(df['id'].unique()) > 0:
            first_machine = df[df['id'] == df['id'].iloc[0]].head(3)
            print(first_machine[['id', 'cycle', 'op1', 's1', 's2']].to_string())
        
        return df
        
    except Exception as e:
        print(f"File processing error: {e}")
        import traceback
        print(f"Full traceback: {traceback.format_exc()}")
        return None

def load_machine_data(machine_id, dataset_type='default'):
    try:
        if dataset_type == 'default':
            test_data = pd.read_csv('Dataset/test_FD001.txt', sep=' ', header=None)
            test_data.columns = ['id', 'cycle', 'op1', 'op2', 'op3'] + [f's{i}' for i in range(1, 24)]
        else:
            test_data = uploaded_datasets.get(dataset_type)
            if test_data is None:
                return None
        
        machine_data = test_data[test_data['id'] == machine_id].copy()
        if machine_data.empty:
            return None
            
        feature_columns = [col for col in machine_data.columns if col not in ['id', 'cycle']]
        return machine_data[feature_columns]
        
    except Exception as e:
        print(f"Data loading error: {e}")
        return None

def get_available_machine_ids(dataset_type='default'):
    try:
        if dataset_type == 'default':
            test_data = pd.read_csv('Dataset/test_FD001.txt', sep=' ', header=None)
            test_data.columns = ['id', 'cycle', 'op1', 'op2', 'op3'] + [f's{i}' for i in range(1, 24)]
        else:
            test_data = uploaded_datasets.get(dataset_type)
            if test_data is None:
                return []
        
        machine_ids = sorted(test_data['id'].unique().tolist())
        return machine_ids
    except Exception as e:
        print(f"Error getting machine IDs: {e}")
        return [1, 2, 3, 4, 5]

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/health')
def health_check():
    models_status = {
        'rul_model': rul_model is not None,
        'failsoon_model': failsoon_model is not None,
        'anomaly_pipeline': anomaly_pipeline is not None,
        'training_scaler': training_scaler is not None
    }
    return jsonify({"status": "ok", "models_loaded": models_status})

@app.route('/api/machine-ids')
def get_machine_ids():
    try:
        dataset_type = request.args.get('dataset', 'default')
        machine_ids = get_available_machine_ids(dataset_type)
        return jsonify({"machine_ids": machine_ids})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/machine/<int:machine_id>')
def get_machine_data_api(machine_id):
    try:
        dataset_type = request.args.get('dataset', 'default')
        machine_data = load_machine_data(machine_id, dataset_type)
        if machine_data is None:
            return jsonify({"error": f"Machine {machine_id} not found"}), 404
        
        print(f"Predicting for machine {machine_id} with {len(machine_data)} cycles...")
        
        rul_data = predict_rul(machine_data)
        fail_soon_data = predict_fail_soon(machine_data)
        anomaly_data = predict_anomalies(machine_data)
        
        health_score = calculate_health_score(rul_data, fail_soon_data, anomaly_data)
        recommendations = generate_recommendations(health_score, rul_data, fail_soon_data, anomaly_data)
        
        fail_prob = fail_soon_data.get('fail_soon_probability', 0)
        if health_score < 25 or fail_prob > 0.85:
            status = 'Critical'
        elif health_score < 40 or fail_prob > 0.65:
            status = 'Danger'
        elif health_score < 60 or fail_prob > 0.4:
            status = 'Warning'
        else:
            status = 'Healthy'
        
        print(f"Prediction complete - Health: {health_score}, Status: {status}")
        
        return jsonify({
            'machine_id': machine_id,
            'status': status,
            'health_score': health_score,
            'rul_data': rul_data,
            'fail_soon_data': fail_soon_data,
            'anomaly_data': anomaly_data,
            'recommendations': recommendations,
            'total_cycles': len(machine_data)
        })
    except Exception as e:
        print(f"API error for machine {machine_id}: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/upload-dataset', methods=['POST'])
def upload_dataset():
    try:
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'success': False, 'error': 'No file selected'}), 400
        
        print(f"Processing uploaded file: {file.filename}")
        
        processed_df = process_uploaded_file(file.stream)
        if processed_df is None:
            return jsonify({'success': False, 'error': 'Failed to process the uploaded file'}), 400
        
        import uuid
        dataset_id = str(uuid.uuid4())[:8]
        uploaded_datasets[dataset_id] = processed_df
        
        machine_ids = sorted(processed_df['id'].unique().tolist())
        
        print(f"Upload successful - Dataset ID: {dataset_id}, Machines: {len(machine_ids)}")
        
        return jsonify({
            'success': True,
            'message': f'Dataset uploaded successfully. Found {len(machine_ids)} machines.',
            'machine_ids': machine_ids,
            'dataset_id': dataset_id
        })
        
    except Exception as e:
        print(f"Upload failed: {e}")
        return jsonify({'success': False, 'error': f'Upload failed: {str(e)}'}), 500

if __name__ == '__main__':
    print("Starting Predictive Maintenance App (With RUL Model)...")
    print("Server running at http://127.0.0.1:5001")
    app.run(debug=True, use_reloader=False, host='127.0.0.1', port=5001)