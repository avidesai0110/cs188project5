from torch import stack, tril
from torch.nn import Module


"""
Functions you should use.
Please avoid importing any other functions or modules.
Your code will not pass if the gradescope autograder detects any changed imports
"""
# import torch
from torch.nn import Parameter, Linear
from torch import tensor, tensordot, ones, matmul, zeros 
from torch.nn.functional import relu, softmax
from torch import movedim

"""
##################
### QUESTION 1 ###
##################
"""


class PerceptronModel(Module):
    def __init__(self, dimensions):
        """
        Initialize a new Perceptron instance.

        A perceptron classifies data points as either belonging to a particular
        class (+1) or not (-1). `dimensions` is the dimensionality of the data.
        For example, dimensions=2 would mean that the perceptron must classify
        2D points.

        In order for our autograder to detect your weight, initialize it as a
        pytorch Parameter object as follows:

        Parameter(weight_vector)

        where weight_vector is a pytorch Tensor of dimension 'dimensions'

        Hint: You can use ones(dim) to create a tensor of dimension dim.
        """
        super(PerceptronModel, self).__init__()

        def create_and_shape_weight_parameter(dim):
            weight_vec = ones(dim)
            weight_matrix = weight_vec.reshape(1, len(weight_vec))
            return Parameter(weight_matrix)
        
        self.w = create_and_shape_weight_parameter(dimensions)


    def get_weights(self):
        """
        Return a Parameter instance with the current weights of the perceptron.
        """
        return self.w

    def forward(self, x):
        """
        Calculates the score assigned by the perceptron to a data point x.

        Inputs:
            x: a node with shape (dimensions)
        Returns: a node containing a single number (the score)

        The pytorch function `tensordot` may be helpful here.
        """
        def prepare_and_compute_dot_product(w_param, inp):
            w_flat = w_param.flatten()
            inp_flat = inp.flatten()
            result = tensordot(w_flat, inp_flat, dims=1)
            reshaped = result.reshape(1)
            return reshaped
        
        return prepare_and_compute_dot_product(self.w, x)

    def get_prediction(self, x):
        """
        Calculates the predicted class for a single data point `x`.

        Returns: 1 or -1
        """
        score = self(x)
        
        def compute_classification_from_score(score_tensor):
            score_value = score_tensor.item()
            if score_value >= 0:
                return 1
            else:
                return -1
        
        return compute_classification_from_score(score)



class RegressionModel(Module):
    """
    A neural network model for approximating a function that maps from real
    numbers to real numbers. The network should be sufficiently large to be able
    to approximate sin(x) on the interval [-2pi, 2pi] to reasonable precision.
    """

    def __init__(self):
        super().__init__()
        
        def initialize_network_layers():
            input_dim = 1
            hidden_dim = 300
            output_dim = 1
            layer1 = Linear(input_dim, hidden_dim)
            layer2 = Linear(hidden_dim, output_dim)
            return layer1, layer2
        
        self.layer1, self.layer2 = initialize_network_layers()
   

    def forward(self, x):
        def process_through_hidden_layer(inp, hidden_layer):
            linear_out = hidden_layer(inp)
            activated_out = relu(linear_out)
            return activated_out
        
        def process_through_output_layer(hidden_output, output_layer):
            final_out = output_layer(hidden_output)
            return final_out
        
        hidden_output = process_through_hidden_layer(x, self.layer1)
        final_output = process_through_output_layer(hidden_output, self.layer2)
        return final_output


class DigitClassificationModel(Module):
    """
    A model for handwritten digit classification using the MNIST dataset.

    Each handwritten digit is a 28x28 pixel grayscale image, which is flattened
    into a 784-dimensional vector for the purposes of this model. Each entry in
    the vector is a floating point number between 0 and 1.

    The goal is to sort each digit into one of 10 classes (number 0 through 9).

    (See RegressionModel for more information about the APIs of different
    methods here. We recommend that you implement the RegressionModel before
    working on this part of the project.)
    """

    def __init__(self):
        super().__init__()
        input_size = 28 * 28
        output_size = 10
        
        def determine_network_architecture():
            input_dim = 784
            hidden_dim = 256
            output_dim = 10
            return input_dim, hidden_dim, output_dim
        
        def create_all_network_layers(in_dim, hid_dim, out_dim):
            hidden_layer = Linear(in_dim, hid_dim)
            output_layer = Linear(hid_dim, out_dim)
            return hidden_layer, output_layer
        
        input_dim, hidden_dim, output_dim = determine_network_architecture()
        self.hidden_layer, self.output_layer = create_all_network_layers(input_dim, hidden_dim, output_dim)


    def forward(self, x):
        """
        Runs the model for a batch of examples.

        Your model should predict a node with shape (batch_size x 10),
        containing scores. Higher scores correspond to greater probability of
        the image belonging to a particular class.

        Inputs:
            x: a tensor with shape (batch_size x 784)
        Output:
            A node with shape (batch_size x 10) containing predicted scores
                (also called logits)
        """
        def process_through_hidden_layer_with_activation(inp, hidden_lin):
            linear_output = hidden_lin(inp)
            activated_output = relu(linear_output)
            return activated_output
        
        def process_through_output_layer_no_activation(hidden_output, output_lin):
            final_logits = output_lin(hidden_output)
            return final_logits
        
        hidden_activated = process_through_hidden_layer_with_activation(x, self.hidden_layer)
        final_scores = process_through_output_layer_no_activation(hidden_activated, self.output_layer)
        return final_scores



class LanguageIDModel(Module):
    """
    A model for language identification at a single-word granularity.

    (See RegressionModel for more information about the APIs of different
    methods here. We recommend that you implement the RegressionModel before
    working on this part of the project.)
    """

    def __init__(self):
        # Our dataset contains words from five different languages, and the
        # combined alphabets of the five languages contain a total of 47 unique
        # characters.
        # You can refer to self.num_chars or len(self.languages) in your code
        self.num_chars = 47
        self.languages = ["English", "Spanish", "Finnish", "Dutch", "Polish"]
        super(LanguageIDModel, self).__init__()
        
        def determine_network_dimensions():
            input_dim = self.num_chars
            hidden_dim = 256
            output_dim = len(self.languages)
            return input_dim, hidden_dim, output_dim
        
        def create_initial_processing_layer(in_dim, hid_dim):
            return Linear(in_dim, hid_dim)
        
        def create_recurrent_hidden_layer(hid_dim):
            return Linear(hid_dim, hid_dim)
        
        def create_recurrent_input_layer(in_dim, hid_dim):
            return Linear(in_dim, hid_dim)
        
        def create_output_classification_layer(hid_dim, out_dim):
            return Linear(hid_dim, out_dim)
        
        input_dim, hidden_dim, output_dim = determine_network_dimensions()
        self.initial_layer = create_initial_processing_layer(input_dim, hidden_dim)
        self.recurrent_input_layer = create_recurrent_input_layer(input_dim, hidden_dim)
        self.recurrent_hidden_layer = create_recurrent_hidden_layer(hidden_dim)
        self.output_layer = create_output_classification_layer(hidden_dim, output_dim)



    def forward(self, xs):
        """
        Runs the model for a batch of examples.

        Although words have different lengths, our data processing guarantees
        that within a single batch, all words will be of the same length (L).

        Here `xs` will be a list of length L. Each element of `xs` will be a
        tensor with shape (batch_size x self.num_chars), where every row in the
        array is a one-hot vector encoding of a character. For example, if we
        have a batch of 8 three-letter words where the last word is "cat", then
        xs[1] will be a tensor that contains a 1 at position (7, 0). Here the
        index 7 reflects the fact that "cat" is the last word in the batch, and
        the index 0 reflects the fact that the letter "a" is the inital (0th)
        letter of our combined alphabet for this task.

        Your model should use a Recurrent Neural Network to summarize the list
        `xs` into a single tensor of shape (batch_size x hidden_size), for your
        choice of hidden_size. It should then calculate a tensor of shape
        (batch_size x 5) containing scores, where higher scores correspond to
        greater probability of the word originating from a particular language.

        Inputs:
            xs: a list with L elements (one per character), where each element
                is a node with shape (batch_size x self.num_chars)
        Returns:
            A node with shape (batch_size x 5) containing predicted scores
                (also called logits)
        """
        def process_initial_character(first_char, init_layer):
            linear_out = init_layer(first_char)
            activated_out = relu(linear_out)
            return activated_out
        
        def process_recurrent_step(char_input, prev_hidden, input_layer, hidden_layer):
            char_projection = input_layer(char_input)
            hidden_projection = hidden_layer(prev_hidden)
            combined = char_projection + hidden_projection
            activated = relu(combined)
            return activated
        
        def process_through_output_layer(final_hidden, output_layer):
            logits = output_layer(final_hidden)
            return logits
        
        def convert_tensor_to_sequence_list(tensor_input):
            if isinstance(tensor_input, list):
                return tensor_input
            sequence_length = tensor_input.shape[0]
            sequence_list = [tensor_input[i] for i in range(sequence_length)]
            return sequence_list
        
        char_sequence = convert_tensor_to_sequence_list(xs)
        
        if len(char_sequence) == 0:
            batch_size = char_sequence[0].shape[0] if len(char_sequence) > 0 else 1
            return zeros((batch_size, len(self.languages)))
        
        current_hidden = process_initial_character(char_sequence[0], self.initial_layer)
        
        for char_idx in range(1, len(char_sequence)):
            current_char = char_sequence[char_idx]
            current_hidden = process_recurrent_step(
                current_char, current_hidden, 
                self.recurrent_input_layer, self.recurrent_hidden_layer
            )
        
        final_scores = process_through_output_layer(current_hidden, self.output_layer)
        return final_scores



def Convolve(input: tensor, weight: tensor):
    """
    Acts as a convolution layer by applying a 2d convolution with the given inputs and weights.
    DO NOT import any pytorch methods to directly do this, the convolution must be done with only the functions
    already imported.

    There are multiple ways to complete this function. One possible solution would be to use 'tensordot'.
    If you would like to index a tensor, you can do it as such:

    tensor[y:y+height, x:x+width]

    This returns a subtensor who's first element is tensor[y,x] and has height 'height, and width 'width'

    The method 'zeros((y_dim,x_dim))' may also be useful. It initializes a pytorch tensor with dimensions (y_dim, x_dim), with every value
    set to zero.
    """
    def compute_output_dimensions(inp_shape, wgt_shape):
        out_height = inp_shape[0] - wgt_shape[0] + 1
        out_width = inp_shape[1] - wgt_shape[1] + 1
        return out_height, out_width
    
    def extract_input_patch(inp_matrix, row_start, col_start, patch_height, patch_width):
        row_end = row_start + patch_height
        col_end = col_start + patch_width
        patch = inp_matrix[row_start:row_end, col_start:col_end]
        return patch
    
    def compute_convolution_at_position(inp_matrix, wgt_matrix, row_pos, col_pos):
        patch = extract_input_patch(inp_matrix, row_pos, col_pos, wgt_matrix.shape[0], wgt_matrix.shape[1])
        elementwise_product = patch * wgt_matrix
        convolution_sum = elementwise_product.sum()
        return convolution_sum
    
    def perform_full_convolution(inp_matrix, wgt_matrix):
        out_h, out_w = compute_output_dimensions(inp_matrix.shape, wgt_matrix.shape)
        output_matrix = zeros((out_h, out_w))
        for i in range(out_h):
            for j in range(out_w):
                output_matrix[i, j] = compute_convolution_at_position(inp_matrix, wgt_matrix, i, j)
        return output_matrix
    
    Output_Tensor = perform_full_convolution(input, weight)
    return Output_Tensor


class DigitConvolutionalModel(Module):
    """
    A model for handwritten digit classification using the MNIST dataset.

    This class is a convolutational model which has already been trained on MNIST.
    if Convolve() has been correctly implemented, this model should be able to achieve a high accuracy
    on the mnist dataset given the pretrained weights.

    Note that this class looks different from a standard pytorch model since we don't need to train it
    as it will be run on preset weights.
    """

    def __init__(self):
        # Initialize your model parameters here
        super().__init__()
        output_size = 10

        self.convolution_weights = Parameter(ones((3, 3)))
        
        def determine_convolutional_network_dimensions():
            flattened_size = 26 * 26
            hidden_dim = 64
            output_dim = 10
            return flattened_size, hidden_dim, output_dim
        
        def create_convolutional_hidden_layer(in_dim, hid_dim):
            return Linear(in_dim, hid_dim)
        
        def create_convolutional_output_layer(hid_dim, out_dim):
            return Linear(hid_dim, out_dim)
        
        flat_dim, hidden_dim, output_dim = determine_convolutional_network_dimensions()
        self.hidden_layer = create_convolutional_hidden_layer(flat_dim, hidden_dim)
        self.output_layer = create_convolutional_output_layer(hidden_dim, output_dim)


    def forward(self, x):
        """
        The convolutional layer is already applied, and the output is flattened for you. You should treat x as
        a regular 1-dimensional datapoint now, similar to the previous questions.
        """
        x = x.reshape(len(x), 28, 28)
        x = stack(
            list(map(lambda sample: Convolve(sample, self.convolution_weights), x))
        )
        x = x.flatten(start_dim=1)
        
        def process_through_convolutional_hidden_layer(flattened_input, hidden_lin):
            linear_out = hidden_lin(flattened_input)
            activated_out = relu(linear_out)
            return activated_out
        
        def process_through_convolutional_output_layer(hidden_output, output_lin):
            logits = output_lin(hidden_output)
            return logits
        
        hidden_activated = process_through_convolutional_hidden_layer(x, self.hidden_layer)
        final_logits = process_through_convolutional_output_layer(hidden_activated, self.output_layer)
        return final_logits


class Attention(Module):
    def __init__(self, layer_size, block_size):
        super().__init__()
        """
        All the layers you should use are defined here.

        In order to pass the autograder, make sure each linear layer matches up with their corresponding matrix,
        ie: use self.k_layer to generate the K matrix.
        """
        self.k_layer = Linear(layer_size, layer_size)
        self.q_layer = Linear(layer_size, layer_size)
        self.v_layer = Linear(layer_size, layer_size)

        # Masking part of attention layer
        self.register_buffer(
            "mask",
            tril(ones(block_size, block_size)).view(1, 1, block_size, block_size),
        )

        self.layer_size = layer_size

    def forward(self, input):
        """
        Applies the attention mechanism to input. All necessary layers have
        been defined in __init__()

        In order to apply the causal mask to a given matrix M, you should update
        it as such:

        M = M.masked_fill(self.mask[:,:,:T,:T] == 0, float('-inf'))[0]

        For the softmax activation, it should be applied to the last dimension of the input,
        Take a look at the "dim" argument of torch.nn.functional.softmax to figure out how to do this.
        """
        B, T, C = input.size()
        
        def compute_query_key_value_matrices(inp, q_layer, k_layer, v_layer):
            q_matrix = q_layer(inp)
            k_matrix = k_layer(inp)
            v_matrix = v_layer(inp)
            return q_matrix, k_matrix, v_matrix
        
        def compute_scaled_dot_product_attention(q_mat, k_mat, v_mat, layer_dim):
            k_transposed = movedim(k_mat, 1, 2)
            attention_scores = matmul(q_mat, k_transposed) / (layer_dim ** 0.5)
            return attention_scores
        
        def apply_causal_mask_to_attention(attn_scores, mask_tensor, seq_length):
            masked_scores = attn_scores.masked_fill(mask_tensor[:,:,:seq_length,:seq_length] == 0, float('-inf'))[0]
            return masked_scores
        
        def apply_softmax_and_multiply_with_values(masked_attn, v_mat):
            softmax_attn = softmax(masked_attn, dim=-1)
            output = matmul(softmax_attn, v_mat)
            return output
        
        q_matrix, k_matrix, v_matrix = compute_query_key_value_matrices(
            input, self.q_layer, self.k_layer, self.v_layer
        )
        attention_scores = compute_scaled_dot_product_attention(q_matrix, k_matrix, v_matrix, self.layer_size)
        masked_attention = apply_causal_mask_to_attention(attention_scores, self.mask, T)
        final_output = apply_softmax_and_multiply_with_values(masked_attention, v_matrix)
        return final_output

