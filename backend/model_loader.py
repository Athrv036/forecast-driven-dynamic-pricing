import os
from stable_baselines3 import DQN

# Paths relative to the backend folder
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "dqn_agent.zip")

model = None

def load_model():
    global model
    if model is None:
        try:
            model = DQN.load(MODEL_PATH)
            print(f"Model loaded successfully from {MODEL_PATH}")
        except Exception as e:
            print(f"Error loading model: {e}")
            model = None
    return model

# load once at startup
load_model()
