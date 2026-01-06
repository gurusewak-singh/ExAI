import joblib
import tensorflow as tf
from tensorflow import keras
from keras.models import load_model
import shap
import pickle
import numpy as np


class BreastCancerExplainer:

  def __init__(self):
    self.scaler = joblib.load('scaler.pkl')
    self.model = load_model('breast_cancer_model.keras')
    # Loading X_train_scaled data
    with open('data.pkl', 'rb') as f:
      self.X_train_scaled, self.X_test_scaled, self.y_train, self.y_test, self.top_features = pickle.load(f)
    # Initializing DeepExplainer by passing model and X_train_scaled data
    self.explainer = shap.DeepExplainer(self.model, self.X_train_scaled)

  def explain_prediction(self, data):
    # scaled_data = self.scaler.transform(data.reshape(1, -1))
    scaled_data = data.reshape(1, -1)
    prediction = self.model.predict(scaled_data)
    # print(f"for shap {scaled_data.shape}")
    # print(f"for gradient {data.shape}")
    shap_values = self.explainer.shap_values(scaled_data)
    integrated_gradients = self.get_integrated_gradients(data)
    grad_list = integrated_gradients.numpy().tolist()
    shap_features = self.get_top_features_shap(shap_values.flatten(), self.top_features)
    grad_features = self.get_top_features_grad(grad_list, self.top_features)
  
    return prediction, shap_values, integrated_gradients, shap_features, grad_features

  def get_top_features_shap(self, shap_values, feature_names, top_k=3):
    idx = np.argsort(np.abs(shap_values.flatten()))[-top_k:][::-1]
    return [(feature_names[i], shap_values[i]) for i in idx]

  def get_top_features_grad(self, grad_values, feature_names, top_k=3):
    idx = np.argsort(np.abs(grad_values))[-top_k:][::-1]
    return [(feature_names[i], grad_values[i]) for i in idx]


  def get_shap_values(self, data):
    shap_values = self.explainer.shap_values(data)
    return shap_values

  def get_gradients(self, input_tensor):
    """Computes the gradients of outputs w.r.t input image.
    Args:
        input_tensor: input tensor (input shape)

    Returns:
        Gradients of the predictions w.r.t input_tensor
    """
    input = tf.cast(input_tensor, tf.float32)
    with tf.GradientTape() as tape:
      tape.watch(input)
      pred = self.model(input)[0]
    grads = tape.gradient(pred, input)
    return grads

  def get_integrated_gradients(self, input, baseline=None, num_steps=100):
    """Computes Integrated Gradients for a predicted label.
    Args:
        input (ndarray): Original input
        pred_idx: Predicted label for the input
        baseline (ndarray): The baseline to start with for interpolation
        num_steps: Number of interpolation steps between the baseline
        and the input used in the computation of integrated gradients.
    Returns:
        Integrated gradients w.r.t input
    """
    # If baseline is not provided, start with a black image
    # having same size as the input image.
    if baseline is None:
      baseline = np.zeros(input.shape).astype(np.float32)
    else:
      baseline = baseline.astype(np.float32)
    # 1. Do interpolation.
    input = input.astype(np.float32)
    interpolated_input = [
        baseline + (step / num_steps) * (input - baseline)
        for step in range(num_steps + 1)
    ]
    interpolated_input = np.array(interpolated_input).astype(np.float32)

    # 2. Preprocess the interpolated input
    # interpolated_input =scaler.transform(interpolated_input)

    # 3. Get the gradients
    grads = []
    for i, inp in enumerate(interpolated_input):
      inp = tf.expand_dims(inp, axis=0)
      grad = self.get_gradients(inp)
      grads.append(grad[0])
    grads = tf.convert_to_tensor(grads, dtype=tf.float32)

    # 4. Approximate the integral using the trapezoidal rule
    grads = (grads[:-1] + grads[1:]) / 2.0
    avg_grads = tf.reduce_mean(grads, axis=0)

    # 5. Calculate integrated gradients and return
    integrated_grads = (input - baseline) * avg_grads
    return integrated_grads

  def explain_prediction_api(self, data):
    """Returns API-friendly format with both SHAP and IG values"""
    prediction, shap_values, ig_values, shap_features, grad_features = self.explain_prediction(data)
    
    pred_val = float(prediction[0][0])
    confidence = pred_val if pred_val > 0.5 else 1 - pred_val
    
    return {
        "prediction": pred_val,
        "diagnosis": "Malignant" if pred_val > 0.5 else "Benign",
        "confidence": round(confidence, 4),
        "shap_features": [
            {"feature": name, "importance": float(val), "direction": "increases risk" if val > 0 else "decreases risk"}
            for name, val in shap_features
        ],
        "ig_features": [
            {"feature": name, "importance": float(val), "direction": "increases risk" if val > 0 else "decreases risk"}
            for name, val in grad_features
        ]
    }



if __name__ == "__main__":
    # Test code - only runs when executing this file directly
    test = BreastCancerExplainer()
    data = test.X_test_scaled[0]
    prediction, shap_values, integrated_gradients, shap_features, grad_features = test.explain_prediction(data)
    grad_list = integrated_gradients.numpy().tolist()
    print(test.explain_prediction_api(data))
