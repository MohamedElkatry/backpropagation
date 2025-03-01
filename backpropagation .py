import numpy as np

def sigmoid(x): return 1 / (1 + np.exp(-x))
def sigmoid_derivative(x): return x * (1 - x)

inputs = np.array([0.05, 0.10])
true_outputs = np.array([0.01, 0.99])
learning_rate = 0.5

weights_input_hidden = np.array([[0.15, 0.20], [0.25, 0.30]])
bias_hidden = 0.35
weights_hidden_output = np.array([[0.40, 0.45], [0.50, 0.55]])
bias_output = 0.60

hidden_outputs = sigmoid(np.dot(inputs, weights_input_hidden) + bias_hidden)
outputs = sigmoid(np.dot(hidden_outputs, weights_hidden_output) + bias_output)

error = 0.5 * np.sum((true_outputs - outputs) ** 2)
print(f"Initial Error: {error:.6f}")

output_delta = (true_outputs - outputs) * sigmoid_derivative(outputs)
hidden_delta = np.dot(output_delta, weights_hidden_output.T) * sigmoid_derivative(hidden_outputs)

weights_hidden_output += learning_rate * np.outer(hidden_outputs, output_delta)
weights_input_hidden += learning_rate * np.outer(inputs, hidden_delta)
bias_output += learning_rate * np.sum(output_delta)
bias_hidden += learning_rate * np.sum(hidden_delta)

outputs = sigmoid(np.dot(sigmoid(np.dot(inputs, weights_input_hidden) + bias_hidden), weights_hidden_output) + bias_output)
error = 0.5 * np.sum((true_outputs - outputs) ** 2)
print(f"Error after update: {error:.6f}")
