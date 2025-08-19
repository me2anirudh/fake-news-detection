from flask import Flask, request, render_template
import pickle
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load model and tokenizer
model = tf.keras.models.load_model("fake_news_model.h5")
with open("tokenizer.pickle", "rb") as handle:
    tokenizer = pickle.load(handle)

max_len = 500  # must match training max_len

# Initialize Flask app
app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        news_text = request.form['news']  # text from form input
        
        # Preprocess the input
        seq = tokenizer.texts_to_sequences([news_text])
        pad_seq = pad_sequences(seq, maxlen=max_len, padding='post', truncating='post')
        
        # Predict
        prediction = model.predict(pad_seq)[0][0]
        result = "Real News" if prediction >= 0.5 else "Fake News"
        
        return render_template('index.html', prediction=result)

if __name__ == "__main__":
    app.run(debug=True)
