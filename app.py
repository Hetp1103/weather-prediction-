import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import requests
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


# ---------------- LOGIN ----------------
def login(username, password):
    return username == "admin" and password == "1234"


st.sidebar.title("Login")
user = st.sidebar.text_input("Username")
pwd = st.sidebar.text_input("Password", type="password")

if not login(user, pwd):
    st.warning("Please Login")
    st.stop()

st.success("Login Successful")

# ---------------- LIVE WEATHER API ----------------
API_KEY = "7ff50448f9566925705178c916713598"


def get_weather(city):
    url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={API_KEY}&units=metric"
    return requests.get(url).json()


st.title("🌦 Smart Weather Prediction System")

city = st.text_input("Enter City Name")

if st.button("Get Live Weather"):
    data = get_weather(city)
    if data["cod"] == 200:
        st.write("Temperature:", data["main"]["temp"], "°C")
        st.write("Humidity:", data["main"]["humidity"], "%")
        st.write("Weather:", data["weather"][0]["description"])
    else:
        st.error("City not found")

# ---------------- ML MODEL ----------------
dataset = pd.read_csv("weather.csv")

X = dataset[["temperature", "humidity", "wind_speed", "pressure"]]
y = dataset["rain"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier()
model.fit(X_train, y_train)

accuracy = accuracy_score(y_test, model.predict(X_test))
st.write("Model Accuracy:", round(accuracy, 2))

# Feature Importance
importances = model.feature_importances_

fig, ax = plt.subplots()
ax.barh(X.columns, importances)
st.pyplot(fig)

# Prediction
st.subheader("Rain Prediction")

temperature = st.slider("Temperature", 0, 50)
humidity = st.slider("Humidity", 0, 100)
wind_speed = st.slider("Wind Speed", 0, 100)
pressure = st.slider("Pressure", 900, 1100)

if st.button("Predict Rain"):
    prediction = model.predict([[temperature, humidity, wind_speed, pressure]])
    if prediction[0] == 1:
        st.success("🌧 Rain Expected")
    else:
        st.error("☀ No Rain Expected")
