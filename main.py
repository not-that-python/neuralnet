import numpy as np
import matplotlib as plt
print(np, plt)

print(np.random.random((2, 3)))

def sigmoid(x):
    return 1 / (1 + np.exp(-x))
def d_sigmoid(x):
    return sigmoid(x) * (1 - sigmoid(x))
def mean_sq_error(val, expected_val):
    return (val - expected_val) ** 2
def d_mean_sq_error(val, expected_val):
    return 2 * (val - expected_val)

# Just for practice: train a neuron-to-neuron network to make the line y = 0.5x - 1
class OneDNet:
    def __init__(self):
        self.bias = 0
        self.weight = (2 * np.random.random()) - 1
    
    def forward_prop(self, node_in):
        return (self.weight * node_in) + self.bias
    
    def average_cost(self, test_in, test_out):
        errors = []
        for i in range(len(test_in)):
            val = sigmoid(self.forward_prop(test_in[i], self.weight, self.bias))
            errors.append(mean_sq_error(val, test_out[i]))
        return sum(errors) / len(errors)
    
    def back_prop(self, prev_val, expected_val):
        z = self.forward_prop(prev_val)
        val = sigmoid(z)
        weight_grad = d_mean_sq_error(val, expected_val) * d_sigmoid(z) * prev_val
        bias_grad = d_mean_sq_error(val, expected_val) * d_sigmoid(z) * 1
        return weight_grad, bias_grad
    
    def improve_net(self, train_in, train_out, lr):
        avg_weight_grad = 0
        avg_bias_grad = 0
        for j in range(len(train_in)):
            prev_val = train_in[j]
            expected_val = train_out[j]
            weight_grad, bias_grad = self.back_prop(prev_val, expected_val)
            avg_weight_grad += weight_grad
            avg_bias_grad += bias_grad
        
        avg_weight_grad /= len(train_in)
        avg_bias_grad /= len(train_in)

        self.weight -= avg_weight_grad*lr
        self.bias -= avg_bias_grad*lr



        