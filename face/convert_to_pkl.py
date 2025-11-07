import pickle
from tensorflow.keras.models import load_model

# Load the trained .h5 model
model = load_model('model/emotion_model.h5')

# Save it as a .pkl file
with open('model/emotion_model.pkl', 'wb') as file:
    pickle.dump(model, file)

print("✅ Model successfully converted to .pkl format!")
