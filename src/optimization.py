
import random
import numpy as np
import pyswarms as ps

from deap import base, creator, tools
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel
from scipy.stats import norm


# =====================================================
# COMMON SETTINGS
# =====================================================

LOWER_BOUNDS = np.array([-3.0, 0.5])
UPPER_BOUNDS = np.array([3.0, 3.0])

# Every algorithm gets exactly 40 model evaluations.
TOTAL_EVALUATIONS = 40

convergence_data = {
    "GA": [],
    "PSO": [],
    "SA": [],
    "Bayesian Optimization": []
}


# =====================================================
# COMMON MODEL EVALUATION
# =====================================================

def evaluate_model(parameters, X_train, y_train, X_val, y_val):

    log_c = float(np.clip(parameters[0], -3, 3))
    fake_weight = float(np.clip(parameters[1], 0.5, 3))

    c_value = 10 ** log_c

    model = LogisticRegression(
        C=c_value,
        class_weight={0: 1, 1: fake_weight},
        max_iter=2000,
        solver="liblinear",
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    return f1_score(
        y_val,
        predictions,
        zero_division=0
    )


# =====================================================
# 1. GENETIC ALGORITHM (GA)
# =====================================================

def genetic_algorithm(X_train, y_train, X_val, y_val):

    print("\n========== GENETIC ALGORITHM ==========")

    random.seed(42)
    np.random.seed(42)

    if not hasattr(creator, "FitnessMaxFakeJob"):
        creator.create(
            "FitnessMaxFakeJob",
            base.Fitness,
            weights=(1.0,)
        )

    if not hasattr(creator, "IndividualFakeJob"):
        creator.create(
            "IndividualFakeJob",
            list,
            fitness=creator.FitnessMaxFakeJob
        )

    toolbox = base.Toolbox()

    toolbox.register("log_c", random.uniform, -3, 3)
    toolbox.register("fake_weight", random.uniform, 0.5, 3)

    toolbox.register(
        "individual",
        tools.initCycle,
        creator.IndividualFakeJob,
        (toolbox.log_c, toolbox.fake_weight),
        n=1
    )

    toolbox.register(
        "population",
        tools.initRepeat,
        list,
        toolbox.individual
    )

    def fitness_function(individual):
        return (
            evaluate_model(
                individual,
                X_train,
                y_train,
                X_val,
                y_val
            ),
        )

    toolbox.register("evaluate", fitness_function)
    toolbox.register("mate", tools.cxBlend, alpha=0.5)
    toolbox.register(
        "mutate",
        tools.mutGaussian,
        mu=0,
        sigma=0.5,
        indpb=0.3
    )
    toolbox.register("select", tools.selTournament, tournsize=3)

    population_size = 8
    generations = 4

    population = toolbox.population(n=population_size)

    best_score = -1
    best_parameters = None

    convergence_data["GA"] = []

    # Initial population: 8 evaluations
    for individual in population:

        score = toolbox.evaluate(individual)[0]
        individual.fitness.values = (score,)

        if score > best_score:
            best_score = score
            best_parameters = list(individual)

        convergence_data["GA"].append(best_score)

    # Four generations x 8 evaluations = 32
    # Total = 8 + 32 = 40 evaluations
    for generation in range(generations):

        offspring = toolbox.select(population, population_size)
        offspring = list(map(toolbox.clone, offspring))

        for child1, child2 in zip(
            offspring[::2],
            offspring[1::2]
        ):

            if random.random() < 0.7:
                toolbox.mate(child1, child2)

        for mutant in offspring:

            if random.random() < 0.3:
                toolbox.mutate(mutant)

        # Repair parameter boundaries and evaluate every offspring
        for individual in offspring:

            individual[0] = float(
                np.clip(individual[0], -3, 3)
            )

            individual[1] = float(
                np.clip(individual[1], 0.5, 3)
            )

            score = toolbox.evaluate(individual)[0]
            individual.fitness.values = (score,)

            if score > best_score:
                best_score = score
                best_parameters = list(individual)

            convergence_data["GA"].append(best_score)

        population = offspring

        print(
            f"Generation {generation + 1}: "
            f"Best F1 = {best_score:.4f}"
        )

    best_c = 10 ** best_parameters[0]
    best_weight = best_parameters[1]

    print("\nBest GA Parameters")
    print("Best C:", best_c)
    print("Best Fake Job Weight:", best_weight)
    print("Best Validation F1:", best_score)
    print("Model evaluations:", len(convergence_data["GA"]))

    return best_c, best_weight, best_score


# =====================================================
# 2. PARTICLE SWARM OPTIMIZATION (PSO)
# =====================================================

def particle_swarm_optimization(
    X_train, y_train, X_val, y_val
):

    print("\n========== PARTICLE SWARM OPTIMIZATION ==========")

    np.random.seed(42)

    best_score = -1
    best_position = None

    convergence_data["PSO"] = []

    def objective_function(particles):

        nonlocal best_score, best_position

        costs = []

        for particle in particles:

            score = evaluate_model(
                particle,
                X_train,
                y_train,
                X_val,
                y_val
            )

            costs.append(1 - score)

            if score > best_score:
                best_score = score
                best_position = particle.copy()

            convergence_data["PSO"].append(best_score)

        return np.array(costs)

    options = {
        "c1": 0.5,
        "c2": 0.3,
        "w": 0.9
    }

    optimizer = ps.single.GlobalBestPSO(
        n_particles=8,
        dimensions=2,
        options=options,
        bounds=(LOWER_BOUNDS, UPPER_BOUNDS)
    )

    # 8 particles x 5 iterations = 40 evaluations
    optimizer.optimize(
        objective_function,
        iters=5,
        verbose=True
    )

    best_c = 10 ** best_position[0]
    best_weight = best_position[1]

    print("\nBest PSO Parameters")
    print("Best C:", best_c)
    print("Best Fake Job Weight:", best_weight)
    print("Best Validation F1:", best_score)
    print("Model evaluations:", len(convergence_data["PSO"]))

    return best_c, best_weight, best_score


# =====================================================
# 3. SIMULATED ANNEALING (SA)
# =====================================================

def simulated_annealing(
    X_train, y_train, X_val, y_val
):

    print("\n========== SIMULATED ANNEALING ==========")

    random.seed(42)
    np.random.seed(42)

    current = np.array([
        random.uniform(-3, 3),
        random.uniform(0.5, 3)
    ])

    # Initial evaluation: 1
    current_score = evaluate_model(
        current,
        X_train,
        y_train,
        X_val,
        y_val
    )

    best = current.copy()
    best_score = current_score

    temperature = 0.05
    cooling_rate = 0.90

    # 1 initial evaluation + 39 iterations = 40
    iterations = TOTAL_EVALUATIONS - 1

    convergence_data["SA"] = [best_score]

    for iteration in range(iterations):

        neighbor = current + np.random.normal(
            loc=0,
            scale=[0.5, 0.25],
            size=2
        )

        neighbor[0] = np.clip(neighbor[0], -3, 3)
        neighbor[1] = np.clip(neighbor[1], 0.5, 3)

        neighbor_score = evaluate_model(
            neighbor,
            X_train,
            y_train,
            X_val,
            y_val
        )

        difference = neighbor_score - current_score

        if difference > 0 or random.random() < np.exp(
            difference / max(temperature, 1e-10)
        ):

            current = neighbor
            current_score = neighbor_score

        if current_score > best_score:
            best = current.copy()
            best_score = current_score

        convergence_data["SA"].append(best_score)

        print(
            f"Iteration {iteration + 1}: "
            f"Best F1 = {best_score:.4f}"
        )

        temperature *= cooling_rate

    best_c = 10 ** best[0]
    best_weight = best[1]

    print("\nBest SA Parameters")
    print("Best C:", best_c)
    print("Best Fake Job Weight:", best_weight)
    print("Best Validation F1:", best_score)
    print("Model evaluations:", len(convergence_data["SA"]))

    return best_c, best_weight, best_score


# =====================================================
# 4. BAYESIAN OPTIMIZATION (BO)
# =====================================================

def bayesian_optimization(
    X_train, y_train, X_val, y_val
):

    print("\n========== BAYESIAN OPTIMIZATION ==========")

    np.random.seed(42)

    # Initial random observations: 5 evaluations
    X_observed = np.random.uniform(
        LOWER_BOUNDS,
        UPPER_BOUNDS,
        size=(5, 2)
    )

    y_observed = np.array([
        evaluate_model(
            point,
            X_train,
            y_train,
            X_val,
            y_val
        )
        for point in X_observed
    ])

    best_index = np.argmax(y_observed)

    best_score = float(y_observed[best_index])
    best_parameters = X_observed[best_index].copy()

    convergence_data["Bayesian Optimization"] = []

    current_best = -1

    for score in y_observed:

        current_best = max(current_best, float(score))
        convergence_data["Bayesian Optimization"].append(
            current_best
        )

    kernel = (
        ConstantKernel(1.0)
        * Matern(length_scale=1.0, nu=2.5)
    )

    gaussian_process = GaussianProcessRegressor(
        kernel=kernel,
        alpha=1e-5,
        normalize_y=True,
        random_state=42,
        n_restarts_optimizer=2
    )

    # 5 initial + 35 Bayesian evaluations = 40
    iterations = TOTAL_EVALUATIONS - 5

    for iteration in range(iterations):

        gaussian_process.fit(
            X_observed,
            y_observed
        )

        candidates = np.random.uniform(
            LOWER_BOUNDS,
            UPPER_BOUNDS,
            size=(500, 2)
        )

        mean, standard_deviation = gaussian_process.predict(
            candidates,
            return_std=True
        )

        standard_deviation = np.maximum(
            standard_deviation,
            1e-9
        )

        # Expected Improvement acquisition function
        improvement = mean - best_score - 0.01

        z = improvement / standard_deviation

        expected_improvement = (
            improvement * norm.cdf(z)
            + standard_deviation * norm.pdf(z)
        )

        next_point = candidates[
            np.argmax(expected_improvement)
        ]

        next_score = evaluate_model(
            next_point,
            X_train,
            y_train,
            X_val,
            y_val
        )

        X_observed = np.vstack([
            X_observed,
            next_point
        ])

        y_observed = np.append(
            y_observed,
            next_score
        )

        if next_score > best_score:
            best_score = next_score
            best_parameters = next_point.copy()

        convergence_data["Bayesian Optimization"].append(
            best_score
        )

        print(
            f"Iteration {iteration + 1}: "
            f"Best F1 = {best_score:.4f}"
        )

    best_c = 10 ** best_parameters[0]
    best_weight = best_parameters[1]

    print("\nBest Bayesian Optimization Parameters")
    print("Best C:", best_c)
    print("Best Fake Job Weight:", best_weight)
    print("Best Validation F1:", best_score)
    print(
        "Model evaluations:",
        len(convergence_data["Bayesian Optimization"])
    )

    return best_c, best_weight, best_score
