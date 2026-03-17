import pickle
import numpy as np

model = pickle.load(open("model.pkl", "rb"))

def predict(data):
    return model.predict(np.array(data).reshape(1,-1))[0]