from flask import Flask, request, jsonify
from flask_cors import CORS
import json
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
CORS(app)

# Load data and prepare the model
with open('BuildWithMumbai_FAQ.json', 'r', encoding='utf-8') as f:
    data = json.load(f)
df = pd.DataFrame(data['questions'])
vectorizer = TfidfVectorizer(stop_words='english')
question_vectors = vectorizer.fit_transform(df['question'])

def get_answer(user_query):
    query_vector = vectorizer.transform([user_query])
    similarities = cosine_similarity(query_vector, question_vectors)
    most_similar_idx = similarities.argmax()
    if similarities[0, most_similar_idx] > 0.2:
        return df['answer'].iloc[most_similar_idx]
    return "I'm sorry, I can't answer that. Please try rephrasing."

# API endpoint
@app.route('/api/chat', methods=['POST'])
def chat():
    user_query = request.json.get('query')
    response = get_answer(user_query)
    return jsonify({'response': response})

# Health check route
@app.route('/')
def index():
    return "Chatbot API is live!"