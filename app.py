from flask import Flask, render_template, request, jsonify, session, redirect, url_for
import joblib
import numpy as np
from functools import wraps
import os
import re
from scipy.sparse import csr_matrix, hstack
import scipy.sparse as sp

app = Flask(__name__)
app.secret_key = 'your_secret_key_here_change_it'

# Demo credentials
DEMO_USER = {
    'username': 'demo',
    'password': 'demo123'
}

# Load the pre-trained model (expects 594 features)
MODEL_PATH = '/home/sakib/data/fariha/random_forest_model.joblib'
model = joblib.load(MODEL_PATH)

# Create or load vectorizer with 594 features
VECTORIZER_PATH = '/home/sakib/data/fariha/Bengali_TfidfVectorizer_594.joblib'
if os.path.exists(VECTORIZER_PATH):
    vectorizer = joblib.load(VECTORIZER_PATH)
else:
    from sklearn.feature_extraction.text import TfidfVectorizer
    vectorizer = TfidfVectorizer(max_features=594, analyzer='char', ngram_range=(1, 3), lowercase=True)
    # Fit on dummy data to initialize
    vectorizer.fit(['dummy text for initialization'])

# Text cleaning function (same as notebook)
def clean_bengali_text(text):
    """Remove non-Bengali characters"""
    text = re.sub('[^\u0980-\u09FF]', ' ', str(text))
    return text.strip()

def transform_text(text):
    """Transform text to 594-feature vector matching model training"""
    cleaned_text = clean_bengali_text(text)
    
    # Transform using vectorizer
    text_vector = vectorizer.transform([cleaned_text])
    
    # Ensure we have exactly 594 features
    if text_vector.shape[1] < 594:
        # Pad with zeros to reach 594 features
        padding = sp.csr_matrix((text_vector.shape[0], 594 - text_vector.shape[1]))
        text_vector = hstack([text_vector, padding])
    elif text_vector.shape[1] > 594:
        # Truncate to 594 features
        text_vector = text_vector[:, :594]
    
    # Convert to dense array for RandomForest
    return text_vector.toarray()

# Color mapping for sentiments (model returns string class names directly)
SENTIMENT_COLOR = {
    'Negative': '#E74C3C',
    'Neutral': '#F39C12',
    'Positive': '#27AE60'
}

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

@app.route('/')
def index():
    if 'user' in session:
        return redirect(url_for('review'))
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        data = request.get_json() if request.is_json else request.form
        username = data.get('username')
        password = data.get('password')
        
        if username == DEMO_USER['username'] and password == DEMO_USER['password']:
            session['user'] = username
            return jsonify({'success': True})
        return jsonify({'success': False, 'message': 'Invalid credentials'})
    
    return render_template('login.html')

@app.route('/review', methods=['GET', 'POST'])
@login_required
def review():
    if request.method == 'POST':
        text = request.form.get('review_text', '').strip()
        
        if not text:
            return render_template('review.html', error='Please enter some text')
        
        try:
            # Transform text to 594-feature vector
            text_vector = transform_text(text)
            
            prediction = model.predict(text_vector)[0]
            probability = model.predict_proba(text_vector)[0]
            
            # Model returns string class names directly: 'Negative', 'Neutral', 'Positive'
            sentiment = prediction
            confidence = float(np.max(probability)) * 100
            color = SENTIMENT_COLOR.get(sentiment, '#95A5A6')
            
            return render_template('review.html', 
                                 review_text=text,
                                 sentiment=sentiment,
                                 confidence=f"{confidence:.2f}",
                                 color=color)
        except Exception as e:
            return render_template('review.html', error=f'Error analyzing text: {str(e)}')
    
    return render_template('review.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

@app.route('/api/predict', methods=['POST'])
@login_required
def predict():
    data = request.get_json()
    text = data.get('text', '').strip()
    
    if not text:
        return jsonify({'error': 'No text provided'}), 400
    
    try:
        # Transform text to 594-feature vector
        text_vector = transform_text(text)
        
        prediction = model.predict(text_vector)[0]
        probability = model.predict_proba(text_vector)[0]
        
        # Model returns string class names directly
        sentiment = prediction
        confidence = float(np.max(probability)) * 100
        
        return jsonify({
            'sentiment': sentiment,
            'confidence': f"{confidence:.2f}",
            'color': SENTIMENT_COLOR.get(sentiment, '#95A5A6')
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
