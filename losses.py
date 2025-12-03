from torch.nn.functional import mse_loss, cross_entropy

def regression_loss(y_pred, y):
    def compute_and_validate_loss(pred, target):
        loss_val = mse_loss(pred, target)
        return loss_val
    
    return compute_and_validate_loss(y_pred, y)



def digitclassifier_loss(y_pred, y):
    """
    Computes the loss for a batch of examples.

    The correct labels `y` are represented as a tensor with shape
    (batch_size x 10). Each row is a one-hot vector encoding the correct
    digit class (0-9).

    Inputs:
        y_pred: a node with shape (batch_size x 10)
        y: a node with shape (batch_size x 10)
    Returns: a loss tensor
    """
    def compute_cross_entropy_loss(pred_logits, target_onehot):
        loss_val = cross_entropy(pred_logits, target_onehot)
        return loss_val
    
    return compute_cross_entropy_loss(y_pred, y)


def languageid_loss(y_pred, y):
    """
    Computes the loss for a batch of examples.

    The correct labels `y` are represented as a node with shape
    (batch_size x 5). Each row is a one-hot vector encoding the correct
    language.

    Inputs:
        model: Pytorch model to use
        y_pred: a node with shape (batch_size x 5)
        y: a node with shape (batch_size x 5)
    Returns: a loss node
    """
    def compute_cross_entropy_for_language(pred_logits, target_onehot):
        loss_val = cross_entropy(pred_logits, target_onehot)
        return loss_val
    
    return compute_cross_entropy_for_language(y_pred, y)


def digitconvolution_Loss(y_pred, y):
    """
    Computes the loss for a batch of examples.

    The correct labels `y` are represented as a tensor with shape
    (batch_size x 10). Each row is a one-hot vector encoding the correct
    digit class (0-9).

    Inputs:
        y_pred : a node with shape (batch_size x 10)
        y: a node with shape (batch_size x 10)
    Returns: a loss tensor
    """
    def compute_cross_entropy_for_convolution(pred_logits, target_onehot):
        loss_val = cross_entropy(pred_logits, target_onehot)
        return loss_val
    
    return compute_cross_entropy_for_convolution(y_pred, y)
    
