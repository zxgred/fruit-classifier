Lab 12 Task - Fruit Classifier (Decision Tree + Flask)

HOW TO RUN (from inside this folder):
1. python -m pip install pandas scikit-learn flask joblib
2. python train_model.py     (prints accuracy + confusion matrix, saves model/model.joblib)
3. python app.py             (starts Flask)
4. Open http://127.0.0.1:5000/ in your browser
5. Press Ctrl+C in the terminal to stop the server

TEST INPUTS (sweetness, sourness, weight):
  3, 8, 100  -> Lemon
  8, 3, 155  -> Orange
  7, 3, 210  -> Apple
  11, 3, 100 -> rejected (error message)
