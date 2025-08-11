from flask import Flask, request, url_for, render_template
import pickle
import os
from form import Form
from model import MNARProcessor
import pandas as pd


app = Flask(__name__)
app.config['SECRET_KEY'] = 'subhi2195'

# Load models with error handling
try:
    processor = pickle.load(open('models/processor.pkl', 'rb'))
    model = pickle.load(open('models/model.pkl','rb'))
    print("Models loaded successfully")
except FileNotFoundError as e:
    print(f"Model files not found: {e}")
    print("Please ensure model.pkl and processor.pkl are in the models/ directory")
except Exception as e:
    print(f"Error loading models: {e}")


@app.route('/')
def home():
    form = Form()
    return render_template('index.html', form=form)

@app.route('/predict-personality', methods=['POST'])
def predict():
    form = Form()
    if form.validate_on_submit():
        try:
            tsa = form.tsa.data        
            sf = form.sf.data
            sea = form.sea.data
            go = form.go.data
            das = form.das.data
            fcs = form.fcs.data
            pf = form.pf.data
            
            features = {
                'Time_spent_Alone': tsa, 
                'Stage_fear': sf, 
                'Social_event_attendance': sea,
                'Going_outside': go, 
                'Drained_after_socializing': das, 
                'Friends_circle_size': fcs,
                'Post_frequency': pf
            }
            
            df = pd.DataFrame([features])  # Wrap in list to make a single row DataFrame
            df_processed = processor.process_mnar_data(df)
            X, _ = processor.prepare_for_modeling(df_processed)
            prediction = model.predict(X)
            
            if 'Introvert' in prediction:
                return render_template('introvert.html')
            else:
                return render_template('extrovert.html')
        except Exception as e:
            print(f"Error during prediction: {e}")
            return render_template('error.html', error=str(e))
    
    return render_template('index.html', form=form)


@app.route('/health')
def health_check():
    return {'status': 'healthy', 'message': 'Flask app is running'}


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)