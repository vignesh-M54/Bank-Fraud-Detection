# Bank Fraud Detection System

A web app that checks bank transactions for fraud using a Random Forest classifier. Users enter transaction details in a web form, and the Flask backend returns whether the transaction looks fraudulent or legitimate.

## Tech Stack
- Python
- Flask
- scikit-learn (Random Forest)
- pandas, NumPy

## Project Structure
- `train.py`: trains the model and saves it to `models/`
- `app.py`: Flask server that loads the model and handles predictions
- `templates/index.html`: the transaction form
- `static/style.css`: styling
- `data/`: transaction data

## How to Run
```bash
pip install flask pandas numpy scikit-learn
python train.py
python app.py
```
Then open http://127.0.0.1:5000/ in your browser.
