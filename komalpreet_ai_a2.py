# ==============================================================
# komalpreet_ai_a2.py
# Wolf-Sheep Ecosystem Simulation with Farmer and Dog Agents
#
# Run using:
#   solara run komalpreet_ai_a2.py
# OR
#   py -3.14 -m solara run komalpreet_ai_a2.py
#
# This simulation models an ecosystem containing:
#   • Sheep (eat grass for energy)
#   • Wolves (hunt sheep)
#   • Farmers (support sheep and control wolves)
#   • Dogs (protect sheep by scaring wolves)
#
# The visualization shows:
#   - Agent positions on the grid
#   - Population trends over time
# ==============================================================

import random
from mesa import Agent, Model
from mesa.space import MultiGrid
from mesa.datacollection import DataCollector

from mesa.visualization.solara_viz import SolaraViz
from mesa.visualization import make_space_component, make_plot_component


# ==============================================================
# AGENT DEFINITIONS
# ==============================================================

class Sheep(Agent):
    """
    Sheep agent.

    Behaviour:
    • Moves randomly to a neighboring cell
    • Eats grass if available to gain energy
    • Loses energy every step
    • Dies if energy reaches zero
    """

    def __init__(self, model, energy: int):
        super().__init__(model)
        self.energy = energy

    def move(self):
        if self.pos is None:
            return

        neighbors = self.model.grid.get_neighborhood(
            self.pos, moore=True, include_center=False
        )

        if neighbors:
            self.model.grid.move_agent(self, random.choice(neighbors))

    def step(self):
        self.move()
        self.energy -= 1

        # Sheep eats grass if the grass is grown
        if self.pos is not None and self.model.grass.get(self.pos, False):
            self.energy += 4
            self.model.grass[self.pos] = False

        if self.energy <= 0:
            self.model.kill_agent(self)


class Wolf(Agent):
    """
    Wolf agent.

    Behaviour:
    • Moves randomly around the grid
    • Hunts sheep located in the same cell
    • Gains energy when eating sheep
    • Can become 'scared' by dogs
    • When scared, wolves avoid cells containing sheep
    """

    def __init__(self, model, energy: int):
        super().__init__(model)
        self.energy = energy
        self.scared_timer = 0

    def move(self):
        if self.pos is None:
            return

        neighbors = self.model.grid.get_neighborhood(
            self.pos, moore=True, include_center=False
        )

        if not neighbors:
            return

        # If scared, wolves avoid cells containing sheep
        if self.scared_timer > 0:
            safe_positions = []

            for p in neighbors:
                cell = self.model.grid.get_cell_list_contents([p])
                if not any(isinstance(a, Sheep) for a in cell):
                    safe_positions.append(p)

            new_pos = random.choice(safe_positions) if safe_positions else random.choice(neighbors)
            self.scared_timer -= 1
        else:
            new_pos = random.choice(neighbors)

        self.model.grid.move_agent(self, new_pos)

    def step(self):
        self.move()
        self.energy -= 1

        # Wolf eats sheep if present in the same cell
        if self.pos is not None:
            cell = self.model.grid.get_cell_list_contents([self.pos])
            sheep_here = [a for a in cell if isinstance(a, Sheep)]

            if sheep_here:
                victim = random.choice(sheep_here)
                self.model.kill_agent(victim)
                self.energy += 20

        if self.energy <= 0:
            self.model.kill_agent(self)


class Farmer(Agent):
    """
    Farmer agent.

    Behaviour:
    • Moves around the grid
    • May regrow grass (10% probability)
    • May feed sheep (25% probability)
    • May remove wolves (50% probability)

    Farmers act as ecosystem managers.
    """

    def __init__(self, model):
        super().__init__(model)

    def move(self):
        if self.pos is None:
            return

        neighbors = self.model.grid.get_neighborhood(
            self.pos, moore=True, include_center=False
        )

        if neighbors:
            self.model.grid.move_agent(self, random.choice(neighbors))

    def step(self):
        self.move()

        if self.pos is None:
            return

        # Sod the grass (make it fully grown)
        if (not self.model.grass.get(self.pos, False)) and (random.random() < 0.10):
            self.model.grass[self.pos] = True

        cell = self.model.grid.get_cell_list_contents([self.pos])

        # Farmer may feed sheep
        sheep_here = [a for a in cell if isinstance(a, Sheep)]
        if sheep_here and random.random() < 0.25:
            random.choice(sheep_here).energy += 2

        # Farmer may remove wolves
        wolves_here = [a for a in cell if isinstance(a, Wolf)]
        if wolves_here and random.random() < 0.50:
            self.model.kill_agent(random.choice(wolves_here))


class Dog(Agent):
    """
    Dog agent (herding dog).

    Behaviour:
    • Moves randomly
    • If it encounters a wolf, the wolf becomes scared
    • Scared wolves avoid sheep for 15 steps
    """

    def __init__(self, model):
        super().__init__(model)

    def move(self):
        if self.pos is None:
            return

        neighbors = self.model.grid.get_neighborhood(
            self.pos, moore=True, include_center=False
        )

        if neighbors:
            self.model.grid.move_agent(self, random.choice(neighbors))

    def step(self):
        self.move()

        if self.pos is None:
            return

        cell = self.model.grid.get_cell_list_contents([self.pos])
        wolves_here = [a for a in cell if isinstance(a, Wolf)]

        for w in wolves_here:
            w.scared_timer = max(w.scared_timer, 15)


# ==============================================================
# MODEL DEFINITION
# ==============================================================

class WolfSheepModel(Model):
    """
    Main ecosystem model.

    Responsible for:
    • Creating the grid
    • Spawning agents
    • Running simulation steps
    • Collecting statistics
    """

    def __init__(
        self,
        *,
        sheep_n=50,
        wolf_n=20,
        farmer_n=3,
        dog_n=3,
        width=20,
        height=20,
        seed=None,
    ):
        super().__init__(seed=seed)

        self.grid = MultiGrid(width, height, torus=True)
        self.running = True

        # Simple scheduler list
        self.agents_list = []

        # Grass state dictionary
        self.grass = {(x, y): True for x in range(width) for y in range(height)}

        # Data collection for plotting
        self.datacollector = DataCollector(
            model_reporters={
                "Sheep": lambda m: m.count_type(Sheep),
                "Wolves": lambda m: m.count_type(Wolf),
                "Farmers": lambda m: m.count_type(Farmer),
                "Dogs": lambda m: m.count_type(Dog),
                "ScaredWolves": lambda m: sum(
                    isinstance(a, Wolf) and a.scared_timer > 0 for a in m.agents_list
                ),
            }
        )

        # Spawn agents
        for _ in range(sheep_n):
            self.spawn(Sheep(self, random.randint(5, 10)))

        for _ in range(wolf_n):
            self.spawn(Wolf(self, random.randint(10, 20)))

        for _ in range(farmer_n):
            self.spawn(Farmer(self))

        for _ in range(dog_n):
            self.spawn(Dog(self))

        self.datacollector.collect(self)

    def spawn(self, agent: Agent):
        self.agents_list.append(agent)

        x = random.randrange(self.grid.width)
        y = random.randrange(self.grid.height)

        self.grid.place_agent(agent, (x, y))

    def kill_agent(self, agent: Agent):
        if agent.pos is not None:
            self.grid.remove_agent(agent)

        if agent in self.agents_list:
            self.agents_list.remove(agent)

    def count_type(self, cls):
        return sum(isinstance(a, cls) for a in self.agents_list)

    def step(self):

        if not self.running:
            return

        random.shuffle(self.agents_list)

        for a in list(self.agents_list):
            if a not in self.agents_list or a.pos is None:
                continue
            a.step()

        self.datacollector.collect(self)

        # Stop simulation if predators or prey disappear
        if self.count_type(Sheep) == 0 or self.count_type(Wolf) == 0:
            self.running = False


# ==============================================================
# VISUALIZATION SETTINGS
# ==============================================================

def agent_portrayal(agent):
    """
    Controls how each agent appears in the grid visualization.
    """

    if isinstance(agent, Sheep):
        return {"color": "tab:blue", "marker": "o", "size": 30, "alpha": 0.9}

    if isinstance(agent, Wolf):
        return {"color": "tab:orange", "marker": "o", "size": 55, "alpha": 0.95}

    if isinstance(agent, Farmer):
        return {"color": "tab:green", "marker": "o", "size": 90, "alpha": 1.0}

    if isinstance(agent, Dog):
        return {"color": "tab:red", "marker": "o", "size": 70, "alpha": 1.0}

    return {"color": "black", "marker": "o", "size": 20, "alpha": 1.0}


# ==============================================================
# INTERFACE PARAMETERS (SLIDERS)
# ==============================================================

model_params = {
    "sheep_n": {"type": "SliderInt", "value": 50, "min": 0, "max": 200, "step": 1, "label": "Initial Sheep"},
    "wolf_n": {"type": "SliderInt", "value": 20, "min": 0, "max": 100, "step": 1, "label": "Initial Wolves"},
    "farmer_n": {"type": "SliderInt", "value": 3, "min": 0, "max": 20, "step": 1, "label": "Farmers"},
    "dog_n": {"type": "SliderInt", "value": 3, "min": 0, "max": 20, "step": 1, "label": "Dogs"},
    "width": {"type": "SliderInt", "value": 20, "min": 5, "max": 60, "step": 1, "label": "Grid Width"},
    "height": {"type": "SliderInt", "value": 20, "min": 5, "max": 60, "step": 1, "label": "Grid Height"},
    "seed": {"type": "SliderInt", "value": 1, "min": 1, "max": 9999, "step": 1, "label": "Random Seed"},
}


# Create model instance
model = WolfSheepModel(
    sheep_n=model_params["sheep_n"]["value"],
    wolf_n=model_params["wolf_n"]["value"],
    farmer_n=model_params["farmer_n"]["value"],
    dog_n=model_params["dog_n"]["value"],
    width=model_params["width"]["value"],
    height=model_params["height"]["value"],
    seed=model_params["seed"]["value"],
)


# Visualization components
space_component = make_space_component(agent_portrayal)
plot_component = make_plot_component(["Sheep", "Wolves", "Farmers", "Dogs", "ScaredWolves"])


# Main Solara visualization page
page = SolaraViz(
    model,
    components=[space_component, plot_component],
    model_params=model_params,
    name="Wolf–Sheep Ecosystem Simulation with Farmers and Herd Dogs",
)