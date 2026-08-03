import numpy as np
import torch
import torch.nn as nn


class Trainer:
    """
    ====================================================================================================================
    INIT ===============================================================================================================
    ====================================================================================================================
    The Trainer class will receive the following inputs
        * model: The model returned by your NAS class
        * train_loader: The train loader created by your DataProcessor
        * valid_loader: The valid loader created by your DataProcessor
        * metadata: A dictionary with information about this dataset, with the following keys:
            'num_classes' : The number of output classes in the classification problem
            'codename' : A unique string that represents this dataset
            'input_shape': A tuple describing [n_total_datapoints, channel, height, width] of the input data
            'time_remaining': The amount of compute time left for your submission
            plus anything else you added in the DataProcessor or NAS classes
    """
    def __init__(self, model, device, train_dataloader, valid_dataloader, metadata, clock):
        self.model = model.to(device)
        self.device = device
        self.train_loader = train_dataloader
        self.valid_loader = valid_dataloader
        self.metadata = metadata
        self.clock = clock

        self.max_epochs = 50
        # Reserve a slice of the remaining budget for prediction/overhead.
        self.time_reserve = 0.1 * clock.check()


    """
    ====================================================================================================================
    TRAIN ==============================================================================================================
    ====================================================================================================================
    The train function will define how your model is trained on the train_dataloader.
    Output: Your *fully trained* model

    See the example submission for how this should look
    """
    def train(self):
        optimizer = torch.optim.SGD(
            self.model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.max_epochs
        )
        criterion = nn.CrossEntropyLoss()

        for epoch in range(self.max_epochs):
            # Stop early if we are about to run out of the allotted budget.
            if self.clock.check() <= self.time_reserve:
                break

            self.model.train()
            for x, y in self.train_loader:
                # Guard within the epoch too - one epoch over a big dataset can
                # overrun the reserve on its own if we only check per epoch.
                if self.clock.check() <= self.time_reserve:
                    break
                x, y = x.to(self.device), y.to(self.device)

                optimizer.zero_grad()
                logits = self.model(x)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()

            scheduler.step()

        return self.model



    """
    ====================================================================================================================
    PREDICT ============================================================================================================
    ====================================================================================================================
    The prediction function will define how the test dataloader will be passed through your model. It will receive:
        * test_dataloader created by your DataProcessor

    And expects as output:
        A list/array of predicted class labels of length=n_test_datapoints, i.e, something like [0, 0, 1, 5, ..., 9]

    See the example submission for how this should look.
    """

    def predict(self, test_loader):
        self.model.eval()
        predictions = []

        with torch.no_grad():
            for batch in test_loader:
                # Test loader yields single-element (inputs,) tuples (no labels).
                x = batch[0].to(self.device)
                logits = self.model(x)
                preds = logits.argmax(dim=1)
                predictions.append(preds.cpu().numpy())

        return np.concatenate(predictions)
