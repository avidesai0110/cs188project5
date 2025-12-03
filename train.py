from torch import no_grad
from torch.utils.data import DataLoader


"""
Functions you should use.
Please avoid importing any other functions or modules.
Your code will not pass if the gradescope autograder detects any changed imports
"""
from torch import optim, tensor
from losses import regression_loss, digitclassifier_loss, languageid_loss, digitconvolution_Loss
from torch import movedim


"""
##################
### QUESTION 1 ###
##################
"""


def train_perceptron(model, dataset):
    """
    Train the perceptron until convergence.
    You can iterate through DataLoader in order to 
    retrieve all the batches you need to train on.

    Each sample in the dataloader is in the form {'x': features, 'label': label} where label
    is the item we need to predict based off of its features.
    """
    with no_grad():
        dataloader = DataLoader(dataset, batch_size=1, shuffle=True)
        
        def process_single_batch(mdl, batch_data):
            input_features = batch_data['x']
            true_label = batch_data['label']
            pred = mdl.get_prediction(input_features)
            label_val = true_label.item()
            is_misclassified = pred != label_val
            return is_misclassified, input_features, label_val
        
        def update_weights_if_needed(mdl, is_wrong, feat, lbl_val):
            if is_wrong:
                update_vector = feat * lbl_val
                mdl.w += update_vector
        
        def process_all_batches_in_epoch(mdl, data_loader):
            mistakes_detected = False
            for batch_item in data_loader:
                is_wrong, features, label_value = process_single_batch(mdl, batch_item)
                update_weights_if_needed(mdl, is_wrong, features, label_value)
                if is_wrong:
                    mistakes_detected = True
            return mistakes_detected
        
        training_active = True
        while training_active:
            mistakes_found = process_all_batches_in_epoch(model, dataloader)
            training_active = mistakes_found


def train_regression(model, dataset):
    def setup_training_environment(mdl):
        batch_size = 32
        learning_rate = 0.0008
        optimizer = optim.Adam(mdl.parameters(), lr=learning_rate)
        return batch_size, optimizer
    
    def extract_and_prepare_batch_data(batch_dict):
        features = batch_dict['x']
        labels = batch_dict['label']
        return features, labels
    
    def execute_training_step(mdl, opt, features, labels):
        opt.zero_grad()
        predictions = mdl(features)
        loss = regression_loss(predictions, labels)
        loss.backward()
        opt.step()
    
    def process_single_training_batch(mdl, opt, batch_data):
        features, labels = extract_and_prepare_batch_data(batch_data)
        execute_training_step(mdl, opt, features, labels)
    
    def train_for_multiple_epochs(mdl, data_loader, opt, num_epochs):
        for epoch_idx in range(num_epochs):
            for batch_item in data_loader:
                process_single_training_batch(mdl, opt, batch_item)
    
    batch_size, optimizer = setup_training_environment(model)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    num_epochs = 700
    train_for_multiple_epochs(model, dataloader, optimizer, num_epochs)


def train_digitclassifier(model, dataset):
    model.train()
    
    def configure_training_hyperparameters():
        batch_size = 64
        learning_rate = 0.001
        target_validation_accuracy = 0.98
        return batch_size, learning_rate, target_validation_accuracy
    
    def setup_optimizer_for_training(mdl, lr_val):
        return optim.Adam(mdl.parameters(), lr=lr_val)
    
    def extract_features_and_labels_from_batch(batch_dict):
        features = batch_dict['x']
        labels = batch_dict['label']
        return features, labels
    
    def perform_single_training_iteration(mdl, opt, features, labels):
        opt.zero_grad()
        predictions = mdl(features)
        loss = digitclassifier_loss(predictions, labels)
        loss.backward()
        opt.step()
    
    def process_training_batch(mdl, opt, batch_data):
        features, labels = extract_features_and_labels_from_batch(batch_data)
        perform_single_training_iteration(mdl, opt, features, labels)
    
    def check_validation_accuracy_threshold(dataset_obj, mdl, target_acc):
        current_acc = dataset_obj.get_validation_accuracy()
        return current_acc >= target_acc
    
    def train_until_convergence(mdl, data_loader, dataset_obj, opt, target_acc):
        max_epochs = 20
        for epoch_num in range(max_epochs):
            for batch_item in data_loader:
                process_training_batch(mdl, opt, batch_item)
            if check_validation_accuracy_threshold(dataset_obj, mdl, target_acc):
                break
    
    batch_size, learning_rate, target_acc = configure_training_hyperparameters()
    optimizer = setup_optimizer_for_training(model, learning_rate)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    train_until_convergence(model, dataloader, dataset, optimizer, target_acc)


def train_languageid(model, dataset):
    """
    Trains the model.

    Note that when you iterate through dataloader, each batch will returned as its own vector in the form
    (batch_size x length of word x self.num_chars). However, in order to run multiple samples at the same time,
    get_loss() and run() expect each batch to be in the form (length of word x batch_size x self.num_chars), meaning
    that you need to switch the first two dimensions of every batch. This can be done with the movedim() function 
    as follows:

    movedim(input_vector, initial_dimension_position, final_dimension_position)

    For more information, look at the pytorch documentation of torch.movedim()
    """
    model.train()
    
    def configure_language_training_hyperparameters():
        batch_size = 32
        learning_rate = 0.0008
        target_validation_accuracy = 0.82
        max_epochs = 30
        return batch_size, learning_rate, target_validation_accuracy, max_epochs
    
    def setup_language_optimizer(mdl, lr_val):
        return optim.Adam(mdl.parameters(), lr=lr_val)
    
    def convert_batch_to_sequence_format(batch_tensor):
        converted = movedim(batch_tensor, 0, 1)
        sequence_length = converted.shape[0]
        batch_list = [converted[i] for i in range(sequence_length)]
        return batch_list
    
    def extract_language_batch_data(batch_dict):
        features_tensor = batch_dict['x']
        labels = batch_dict['label']
        return features_tensor, labels
    
    def execute_language_training_step(mdl, opt, features_list, labels):
        opt.zero_grad()
        predictions = mdl(features_list)
        loss = languageid_loss(predictions, labels)
        loss.backward()
        opt.step()
    
    def process_language_training_batch(mdl, opt, batch_data):
        features_tensor, labels = extract_language_batch_data(batch_data)
        features_list = convert_batch_to_sequence_format(features_tensor)
        execute_language_training_step(mdl, opt, features_list, labels)
    
    def check_language_validation_threshold(dataset_obj, mdl, target_acc):
        current_acc = dataset_obj.get_validation_accuracy()
        return current_acc >= target_acc
    
    def train_language_model_until_convergence(mdl, data_loader, dataset_obj, opt, target_acc, max_epochs):
        for epoch_num in range(max_epochs):
            for batch_item in data_loader:
                process_language_training_batch(mdl, opt, batch_item)
            if check_language_validation_threshold(dataset_obj, mdl, target_acc):
                break
    
    batch_size, learning_rate, target_acc, max_epochs = configure_language_training_hyperparameters()
    optimizer = setup_language_optimizer(model, learning_rate)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    train_language_model_until_convergence(model, dataloader, dataset, optimizer, target_acc, max_epochs)



def Train_DigitConvolution(model, dataset):
    def configure_convolution_training_hyperparameters():
        batch_size = 32
        learning_rate = 0.001
        max_epochs = 15
        return batch_size, learning_rate, max_epochs
    
    def setup_convolution_optimizer(mdl, lr_val):
        return optim.Adam(mdl.parameters(), lr=lr_val)
    
    def extract_convolution_batch_data(batch_dict):
        features = batch_dict['x']
        labels = batch_dict['label']
        return features, labels
    
    def execute_convolution_training_step(mdl, opt, features, labels):
        opt.zero_grad()
        predictions = mdl(features)
        loss = digitconvolution_Loss(predictions, labels)
        loss.backward()
        opt.step()
    
    def process_convolution_training_batch(mdl, opt, batch_data):
        features, labels = extract_convolution_batch_data(batch_data)
        execute_convolution_training_step(mdl, opt, features, labels)
    
    def train_convolution_model_for_epochs(mdl, data_loader, opt, num_epochs):
        for epoch_num in range(num_epochs):
            for batch_item in data_loader:
                process_convolution_training_batch(mdl, opt, batch_item)
    
    batch_size, learning_rate, max_epochs = configure_convolution_training_hyperparameters()
    optimizer = setup_convolution_optimizer(model, learning_rate)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    train_convolution_model_for_epochs(model, dataloader, optimizer, max_epochs)
