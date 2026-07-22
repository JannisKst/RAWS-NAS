import random

import numpy as np
from submission.model import Architecture, Network, NUM_EDGES, NUM_OPS
import torch
import torch.nn as nn
import time

class NAS:
    """
    ====================================================================================================================
    INIT ===============================================================================================================
    ====================================================================================================================
    The NAS class will receive the following inputs
        * train_loader: The train loader created by your DataProcessor
        * valid_loader: The valid loader created by your DataProcessor
        * metadata: A dictionary with information about this dataset, with the following keys:
            'num_classes' : The number of output classes in the classification problem
            'codename' : A unique string that represents this dataset
            'input_shape': A tuple describing [n_total_datapoints, channel, height, width] of the input data
            'time_remaining': The amount of compute time left for your submission
            plus anything else you added in the DataProcessor

        You can modify or add anything into the metadata that you wish,
        if you want to pass messages between your classes,
    """
    def __init__(self, train_loader, valid_loader, metadata, clock):
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.metadata = metadata
        self.clock=clock

        self.cache = {}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.train_epochs = 5

        # Model shape derived from dataset metadata.
        self.num_classes = metadata["num_classes"]
        self.input_channels = metadata["input_shape"][1]

        # Fraction of the remaining time budget to reserve for the final
        # Trainer stage; search stops once this reserve is reached.
        self.search_time_reserve = 0.3 * self.clock.check()


    """
    ====================================================================================================================
    SEARCH =============================================================================================================
    ====================================================================================================================
    The search function is called with no arguments, and expects a PyTorch model as output. Use this to
    perform your architecture search. 
    """
    def search(self):
        evo = RegularizedEvolution(
            population_size=30,
            sample_size=8
        )

        # Evaluate initial population (guarding the time budget as we go)
        print("Starting initial population evaluation", flush=True)
        counter = 0
        for arch in evo.population:
            print(counter, flush=True)
            counter += 1
            if self.clock.check() <= self.search_time_reserve:
                break
            arch.fitness = self.evaluate(arch)
        print("Ending initial population evaluation", flush=True)

        # Drop any architectures we did not get to evaluate before the budget ran out
        evo.population = [a for a in evo.population if a.fitness is not None]
        best = max(evo.population, key=lambda x: x.fitness)

        # Keep evolving while there is time left in the search budget
        while self.clock.check() > self.search_time_reserve:
            child = evo.step(self.evaluate)

            if child.fitness > best.fitness:
                best = child

        return self.build_model(best)
    
    def build_model(self, architecture : Architecture):
        """
        Instantiates a Network for the given architecture, using the number of
        classes and input channels derived from the dataset metadata.

        Parameters
        ----------
        architecture : Architecture
            architecture defining the searched cell

        Returns
        -------
        Network
            an untrained model implementing the architecture
        """
        return Network(
            architecture,
            num_classes=self.num_classes,
            input_channels=self.input_channels,
        )

    def evaluate(self, architecture : Architecture):
        """
        Evaluates a model build from the given dataset

        Parameters
        ----------
        architecture : Architecture
            architecture from which model should be build from
            TODO could turn this into a list of 3 architectures
        """
        key = tuple(architecture.genes)
        if key in self.cache:
            return self.cache[key]

        model = self.build_model(architecture).to(self.device)

        optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        criterion = nn.CrossEntropyLoss()

        best_epoch_acc = 0
        bad_epochs = 0
        for epoch in range(self.train_epochs):
            if self.clock.check() <= self.search_time_reserve:
                break
            model.train()
            for x, y in self.train_loader:
                # Also bail mid-epoch: on a large dataset a single epoch can
                # already eat the whole reserve if we only checked once per epoch.
                if self.clock.check() <= self.search_time_reserve:
                    break
                x, y = x.to(self.device), y.to(self.device)

                optimizer.zero_grad()
                logits = model(x)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()

            acc = self.validate(model)
            if acc > best_epoch_acc + 0.002:
                best_epoch_acc = acc
                bad_epochs = 0
            else:
                bad_epochs += 1
            
            if bad_epochs >= 2:
                print(f"Stopping early after {epoch+1} epochs")
                break

        self.cache[key] = best_epoch_acc
        return best_epoch_acc
    
    def validate(self, model):
        """
        Validate model using valid_loader

        Parameters
        ----------
        model : nn.Module
            model to be validated
        key : list[int]
            genes from the architecture used for caching already evaluated models
        """
        model.eval()
        correct, total = 0, 0

        with torch.no_grad():
            for x, y in self.valid_loader:
                x, y = x.to(self.device), y.to(self.device)

                logits = model(x)
                pred = logits.argmax(dim=1)

                correct += (pred == y).sum().item()
                total += y.size(0)

        acc = correct / total
        return acc


class RegularizedEvolution:
    def __init__(self,
                 population_size,
                 sample_size):

        self.population_size = population_size
        self.sample_size = sample_size
        self.num_iterations = 0

        self.population = [
            Architecture.random()
            for _ in range(population_size)
        ]

    def step(self, evaluate):
        """
        One step of the Evolution
        selection -> mutation -> evaluation

        Parameters
        ----------
        evaluate : Callable
            function that is used to evaluate the architectures model
        """
        print(f"Starting iteration {self.num_iterations}", flush=True)
        start = time.perf_counter()

        parent = self.select_parent()
        child = self.mutate(parent)
        child.fitness = evaluate(child)
        self.population.append(child)
        if len(self.population) > self.population_size:
            self.population.pop(0)
        
        self.num_iterations += 1
        elapsed = time.perf_counter() - start
        print(f"Finished iteration in {elapsed:.2f} seconds", flush=True)
        return child

    def mutate(self, parent):
        """
        mutates an architecture by changing one value in the genes to a random other value

        Parameters
        ----------
        parent : Architecture
            Architecture that is to be mutated

        Returns
        -------
        child : Architecture
            Architecture after mutation
        """
        child = Architecture(genes=parent.genes.copy())
        edge = np.random.randint(NUM_EDGES)
        old = child.genes[edge]
        choices = [i for i in range(NUM_OPS) if i != old]
        child.genes[edge] = np.random.choice(choices)
        return child
    
    def select_parent(self):
        """
        Select the best performing architecture from a subset of the population.
        Subset size is defined by `self.sample_size`
        """
        candidates = random.sample(self.population, self.sample_size)
        return max(candidates, key=lambda x: x.fitness)
