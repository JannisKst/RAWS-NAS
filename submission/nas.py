import random

import numpy as np
from model import Architecture, Network, NUM_EDGES, NUM_OPS
from retrieval.task2vec_embedding import Task2VecEmbedder
from retrieval.simple_embedding import TrainingDynamicsEmbedder
from retrieval.memory_bank import MemoryBank   
from retrieval.abstract_embedder import get_dataset_embedding
import torch
import torch.nn as nn
import time
import os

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
        self.train_epochs = 10

        self.population_size = metadata.get("population_size", 30)
        self.sample_size = metadata.get("sample_size", 8)

        self.seed = metadata.get("seed", 42)
        random.seed(self.seed)
        np.random.seed(self.seed)

        torch.manual_seed(self.seed)
        torch.cuda.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)

        # Model shape derived from dataset metadata.
        self.num_classes = metadata["num_classes"]
        self.input_channels = metadata["input_shape"][1]
        self.log = metadata.get("log", False)

        self.max_evaluations = metadata.get("max_evaluations", 1000000)

        # Fraction of the remaining time budget to reserve for the final
        # Trainer stage; search stops once this reserve is reached.
        self.search_time_reserve = metadata.get("search_time_reserve", 0.3) * self.clock.check()
        self.strategy = self.metadata.get("warmstart_strategy", "task2vec")
        self.random_reserve = self.metadata.get("random_reserve", 5) if self.strategy in ("task2vec", "simple", "random_bank") else None
        self.architecture_selection = self.metadata.get("architecture_selection", "weighted") if self.strategy in ("task2vec", "simple") else None
        self.num_neighbours = self.metadata.get("num_neighbours", 5) if self.strategy in ("task2vec", "simple") else None
        self.archs_per_neighbour = self.metadata.get("archs_per_neighbour", 5) if self.strategy in ("task2vec", "simple") else None
        self.temperature = self.metadata.get("temperature", 0.2) if self.strategy in ("task2vec", "simple") else None

        self.file_path = self.metadata.get("file_path", f"run_logs/{self.metadata['codename']}_{self.strategy}_WF{self.architecture_selection}.npz")

        if self.log:
            self.history = {
                "config": self.compute_config(),
                "evaluations": [],
            }
        self.absolute_start_time = time.perf_counter()


    def compute_config(self):
        if not self.log:
            return

        config = {
            "dataset": self.metadata["codename"],
            "warmstart_strategy": self.strategy,
            "population_size": self.population_size,
            "sample_size": self.sample_size,
            "seed": self.seed,
        }

        if self.strategy in ("task2vec", "simple"):
            config["num_neighbours"] = self.num_neighbours
            config["archs_per_neighbour"] = self.archs_per_neighbour
            config["architecture_selection"] = self.architecture_selection
            config["temperature"] = self.temperature

        if self.strategy in ("task2vec", "simple", "random_bank"):
            config["random_reserve"] = self.random_reserve

        return config

    """
    ====================================================================================================================
    SEARCH =============================================================================================================
    ====================================================================================================================
    The search function is called with no arguments, and expects a PyTorch model as output. Use this to
    perform your architecture search. 
    """
    def search(self):
        evo = RegularizedEvolution(
            population_size=self.population_size,
            sample_size=self.sample_size,
            initial_population=self.build_initial_population()
        )

        # Evaluate initial population (guarding the time budget as we go)
        print("Starting initial population evaluation", flush=True)
        generation = 1
        actual_evaluations = 0
        for arch in evo.population:
            start = time.perf_counter()
            print(f"gen: {generation}", flush=True)
            if self.clock.check() <= self.search_time_reserve or actual_evaluations >= self.max_evaluations:
                break
            if arch.fitness is None:
                arch.fitness, _ = self.evaluate(arch)
                actual_evaluations += 1

            evaluated = [
                a.fitness for a in evo.population 
                if a.fitness is not None
            ]
            best_fitness=max(evaluated) if evaluated else None
            
            self.log_evaluation(
                genes=arch.genes,
                fitness=arch.fitness,
                generation=generation,
                initial_population=True,
                best_fitness=best_fitness,
                elapsed_time=time.perf_counter() - start,
            )
            generation += 1
        print("Ending initial population evaluation", flush=True)

        # Drop any architectures we did not get to evaluate before the budget ran out
        evo.population = [a for a in evo.population if a.fitness is not None]
        best = max(evo.population, key=lambda x: x.fitness)

        # Keep evolving while there is time left in the search budget
        while self.clock.check() > self.search_time_reserve and actual_evaluations < self.max_evaluations:
            start = time.perf_counter()
            child, cached = evo.step(self.evaluate)

            if child.fitness > best.fitness:
                best = child

            self.log_evaluation(
                genes=child.genes,
                fitness=child.fitness,
                generation=generation,
                initial_population=False,
                best_fitness=best.fitness,
                elapsed_time=time.perf_counter() - start,
                cached=cached
            )
            generation += 1
            if not cached:
                actual_evaluations += 1
        if self.log:
            self.history["result"] = {
                "best_fitness": best.fitness,
                "best_genes": list(map(int, best.genes)),
                "num_evaluations": len(self.history["evaluations"]),
                "elapsed_time": time.perf_counter() - self.absolute_start_time,
            }

            os.makedirs(os.path.dirname(self.file_path), exist_ok=True)
            np.savez(
                self.file_path,
                config=np.array([self.history["config"]], dtype=object),
                evaluations=np.array(self.history["evaluations"], dtype=object),
                result=np.array([self.history["result"]], dtype=object)
            )

        return self.build_model(best)

    def log_evaluation(self, genes, fitness, best_fitness, elapsed_time, generation, initial_population, cached=False):
        if not self.log:
            return
        self.history["evaluations"].append({
            "genes": list(map(int, genes)),
            "fitness": fitness,
            "best_fitness": best_fitness,
            "time": elapsed_time,
            "absolute_time": time.perf_counter() - self.absolute_start_time,
            "generation": generation,
            "initial_population": initial_population,
            "cached": cached,
        })

    def build_initial_population(self):
        if self.strategy in ("task2vec", "simple", "random_bank"):
            memory_bank = MemoryBank.load("bank.npz") #TODO Change this to "bank.npz"

        if self.strategy == "random":
            return [Architecture.random() for _ in range(self.population_size)]
        elif self.strategy in ("task2vec", "simple"):
            assert self.num_neighbours * self.archs_per_neighbour + self.random_reserve == self.population_size
            if self.strategy == "task2vec":
                embedder = Task2VecEmbedder(
                    self.train_loader.dataset,
                    num_classes=self.num_classes, 
                    in_channels=self.input_channels, 
                    device=self.device,
                )
            else:
                embedder = TrainingDynamicsEmbedder(
                    self.train_loader.dataset,
                    num_classes=self.num_classes, 
                    in_channels=self.input_channels, 
                    device=self.device
                )
            embedding = get_dataset_embedding(self.metadata["codename"], embedder, embedder.seed, self.log)
            architectures, neighbours, distances = memory_bank.retrieve(embedding, embedder=self.strategy, k=self.num_neighbours)
            if self.log:
                self.history["config"]["neighbours"] = neighbours
                self.history["config"]["distances"] = distances
            final = []
            for archs in architectures:
                print(f"Architectures retrieved: {archs}\n")
                if self.architecture_selection == "weighted":
                    fitness = np.array([a["fitness"] for a in archs])
                    fitness = (fitness - fitness.mean()) / (fitness.std() + 1e-8)

                    weights = np.exp(fitness / self.temperature)
                    weights /= weights.sum()
                    idx = np.random.choice(
                        len(archs),
                        size=self.archs_per_neighbour,
                        replace=False,
                        p=weights
                    )
                    selected = [Architecture(archs[i]["genes"]) for i in idx]
                elif self.architecture_selection == "random":
                    num_select = min(self.archs_per_neighbour, len(archs))
                    selected = random.sample(archs, num_select)
                    selected = [Architecture(arch["genes"]) for arch in selected]
                elif self.architecture_selection == "top":
                    archs = sorted(
                        archs,
                        key=lambda x: x["fitness"],
                        reverse=True
                    )
                    selected = [
                        Architecture(arch["genes"])
                        for arch in archs[:self.archs_per_neighbour]
                    ]
                print(f"Selected: {selected}\n")
                final.extend(selected)
            final.extend([Architecture.random() for _ in range(self.random_reserve)])
            assert len(final) == self.population_size, (
                f"Expected {self.population_size}, got {len(final)}"
            )
            return final
        elif self.strategy == "random_bank":
            all_architectures = []
            for entry in memory_bank.entries:
                all_architectures.extend(entry["architectures"])
            architectures = random.sample(all_architectures, self.population_size - self.random_reserve)
            architectures = [Architecture(a["genes"]) for a in architectures]
            architectures.extend([Architecture.random() for _ in range(self.random_reserve)])
            return architectures
        else:
            raise ValueError(self.strategy)

    def estimate_fitness(self, architectures, num_samples=2):
        # Pick anchor architectures
        unique = {}
        for arch in architectures:
            unique.setdefault(arch.fitness, []).append(arch)

        if len(unique) < num_samples:
            return architectures

        values = random.sample(list(unique.keys()), num_samples)
        anchors = [random.choice(unique[value]) for value in values]

        old_scores = []
        new_scores = []
        for arch in anchors:
            architecture = Architecture(
                genes=arch.genes
            )
            # expensive part: train/evaluate on current dataset
            new_fitness, _ = self.evaluate(architecture)
            old_scores.append(arch.fitness)
            new_scores.append(new_fitness)

        old_scores = np.array(old_scores)
        new_scores = np.array(new_scores)

        # Fit linear transformation
        if num_samples == 2:
            denominator = old_scores[0] - old_scores[1]
            # Avoid division by zero
            if abs(denominator) < 1e-8:
                return architectures
            alpha = (
                new_scores[0] - new_scores[1]
            ) / denominator
            beta = new_scores[0] - alpha * old_scores[0]
        else:
            # More robust least squares version
            alpha, beta = np.polyfit(
                old_scores,
                new_scores,
                deg=1
            )

        estimated = []
        for arch in architectures:
            estimated_score = alpha * arch.fitness + beta
            estimated.append(
                Architecture(
                    genes=arch.genes,
                    fitness=float(estimated_score)
                )
            )

        return estimated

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
            return self.cache[key], True

        model = self.build_model(architecture).to(self.device)

        optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        criterion = nn.CrossEntropyLoss()

        best_epoch_acc = 0
        bad_epochs = 0
        min_epochs = 5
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
            
            if bad_epochs >= 3 and epoch >= min_epochs:
                print(f"Stopping early after {epoch+1} epochs")
                break

        self.cache[key] = best_epoch_acc
        return best_epoch_acc, False
    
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
                 sample_size,
                 initial_population):

        self.population_size = population_size
        self.sample_size = sample_size
        self.num_iterations = 0

        self.population = initial_population

    def step(self, evaluate):
        """
        One step of the Evolution
        selection -> mutation -> evaluation

        Parameters
        ----------
        evaluate : Callable
            function that is used to evaluate the architectures model
        """
        parent = self.select_parent()
        child = self.mutate(parent)
        child.fitness, cached = evaluate(child)
        self.population.append(child)
        if len(self.population) > self.population_size:
            self.population.pop(0)
        
        self.num_iterations += 1
        return child, cached

    def mutate(self, parent):
        """
        Mutates an architecture by changing one or more values in the genes.

        With probability 10%, two genes are mutated instead of one to improve
        exploration and avoid premature convergence.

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

        # 10% chance of performing a stronger mutation
        num_mutations = 2 if np.random.random() < 0.1 else 1

        edges = np.random.choice(
            NUM_EDGES,
            size=num_mutations,
            replace=False,
        )

        for edge in edges:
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
