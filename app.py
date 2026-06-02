from flask import Flask, render_template, request, send_file
import joblib
import pandas as pd
from reportlab.pdfgen import canvas

app = Flask(__name__)

model = joblib.load("models/churn_model.pkl")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    tenure = float(request.form['tenure'])
    monthlycharges = float(request.form['monthlycharges'])
    totalcharges = float(request.form['totalcharges'])

    data = pd.DataFrame([[tenure, monthlycharges, totalcharges]],
    columns=['tenure', 'MonthlyCharges', 'TotalCharges'])

    prediction = model.predict(data)

    result = "Customer Will Churn" if prediction[0] == 1 else "Customer Will Stay"

    return render_template('index.html', prediction_text=result)

@app.route('/report')
def report():

    pdf = "customer_report.pdf"

    c = canvas.Canvas(pdf)

    # Title
    c.setFont("Helvetica-Bold", 20)
    c.drawString(150, 800, "Customer Churn Report")

    # Content
    c.setFont("Helvetica", 14)

    c.drawString(100, 740, "Project Name:")
    c.drawString(260, 740, "Customer Churn Prediction System")

    c.drawString(100, 700, "Technology:")
    c.drawString(260, 700, "Python, Flask, Machine Learning")

    c.drawString(100, 660, "Algorithm Used:")
    c.drawString(260, 660, "Random Forest Classifier")

    c.drawString(100, 620, "Purpose:")
    c.drawString(260, 620, "Predict customer churn behavior")

    c.drawString(100, 580, "Status:")
    c.drawString(260, 580, "Project Running Successfully")

    c.drawString(100, 520, "Developed By:")
    c.drawString(260, 520, "Muhammed Fidhan")

    c.save()

    return send_file(pdf, as_attachment=True)

if __name__ == '__main__':
    app.run(debug=True)