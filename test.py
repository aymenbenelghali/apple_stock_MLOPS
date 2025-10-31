import requests

url = "http://127.0.0.1:5000/predict"
data = {
    "Previous Close": 190.23,
    "Daily Return": 0.012,
    "Volume Change": -0.045,
    "7-Day MA": 189.76,
    "30-Day MA": 187.91,
    "RSI": 55.2,
    "Upper Band": 195.0,
    "Lower Band": 180.5
}
response = requests.post(url, json=data)
print(response.json())
