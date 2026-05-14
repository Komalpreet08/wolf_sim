# ==============================================================
# a3_komalpreet_fast.py
# Faster LLM-Based Mesa Agent Simulation with Better AgentBook
# ==============================================================

import random
import html
from dataclasses import dataclass
from typing import List

import torch
from transformers import pipeline
from mesa import Agent, Model
from mesa.space import MultiGrid


# ==============================================================
# CONFIG
# ==============================================================

GRID_WIDTH = 10
GRID_HEIGHT = 10

INITIAL_SHEEP = 4
INITIAL_WOLVES = 2
INITIAL_DOGS = 1
INITIAL_FARMERS = 1

MAX_STEPS = 10

HF_MODEL_NAME = "distilgpt2"

LLM_ACTION_PROBABILITY = 0.25
POST_PROBABILITY = 0.55
MAX_POST_CHARS = 260


# ==============================================================
# MEMORY
# ==============================================================

@dataclass
class MemoryItem:
    text: str
    importance: int

    def __str__(self) -> str:
        return f"[imp={self.importance}] {self.text}"


# ==============================================================
# BASE AGENT
# ==============================================================

class BaseLLMAgent(Agent):
    def __init__(self, model):
        super().__init__(model)
        self.energy = random.randint(6, 12)
        self.hunger = random.randint(0, 4)
        self.fear = 0
        self.memory: List[MemoryItem] = []

    def add_memory(self, text: str, importance: int = 3) -> None:
        self.memory.append(MemoryItem(text=text, importance=importance))
        self.memory = sorted(self.memory, key=lambda m: m.importance, reverse=True)[:6]

    def top_memories_text(self) -> str:
        if not self.memory:
            return "No important memories yet."
        return "; ".join(str(m) for m in self.memory[:3])

    def short_memory_summary(self) -> str:
        if not self.memory:
            return "No important memories yet."
        return " | ".join(m.text for m in self.memory[:2])

    def move_random(self) -> None:
        neighbors = self.model.grid.get_neighborhood(
            self.pos, moore=True, include_center=False
        )
        if neighbors:
            self.model.grid.move_agent(self, random.choice(neighbors))

    def move_direction(self, direction: str) -> None:
        x, y = self.pos
        moves = {
            "up": (x, (y - 1) % self.model.grid.height),
            "down": (x, (y + 1) % self.model.grid.height),
            "left": ((x - 1) % self.model.grid.width, y),
            "right": ((x + 1) % self.model.grid.width, y),
            "stay": (x, y),
        }
        target = moves.get(direction.lower())

        if target is None:
            self.move_random()
            return

        if direction.lower() != "stay":
            self.model.grid.move_agent(self, target)

    def observe_nearby(self):
        neighbors = self.model.grid.get_neighborhood(
            self.pos, moore=True, include_center=False
        )
        return self.model.grid.get_cell_list_contents(neighbors)

    def summarize_nearby(self) -> str:
        nearby_agents = self.observe_nearby()
        sheep_count = sum(isinstance(a, Sheep) for a in nearby_agents)
        wolf_count = sum(isinstance(a, Wolf) for a in nearby_agents)
        dog_count = sum(isinstance(a, Dog) for a in nearby_agents)
        farmer_count = sum(isinstance(a, Farmer) for a in nearby_agents)
        grass_here = self.model.grass.get(self.pos, False)

        return (
            f"sheep:{sheep_count}, wolves:{wolf_count}, "
            f"dogs:{dog_count}, farmers:{farmer_count}, grass:{grass_here}"
        )

    def build_action_prompt(self, role: str, objective: str) -> str:
        return (
            f"Role:{role}\n"
            f"Pos:{self.pos}\n"
            f"Energy:{self.energy} Hunger:{self.hunger} Fear:{self.fear}\n"
            f"Memory:{self.top_memories_text()}\n"
            f"Nearby:{self.summarize_nearby()}\n"
            f"Objective:{objective}\n"
            f"Choose one: up, down, left, right, stay.\n"
            f"Format exactly:\n"
            f"ACTION: <move>\n"
            f"REASON: <short reason>"
        )

    def ask_for_action(self, role: str, objective: str):
        prompt = self.build_action_prompt(role, objective)
        reply = self.model.ask_llm(prompt, max_new_tokens=16)

        action = self.model.extract_action(reply)
        reason = self.model.extract_reason(reply)

        if action is None:
            action = random.choice(["up", "down", "left", "right", "stay"])
        if not reason:
            reason = "Reacting to nearby conditions."

        return action, reason[:120]

    def create_simple_post(self, reason: str) -> str:
        nearby_summary = self.summarize_nearby()
        memory_summary = self.short_memory_summary()

        msg = (
            f"{reason} "
            f"My current state is Energy:{self.energy}, Hunger:{self.hunger}, Fear:{self.fear}. "
            f"Nearby I notice {nearby_summary}. "
            f"Recent memory: {memory_summary}."
        )
        return msg[:MAX_POST_CHARS]


# ==============================================================
# SHEEP
# ==============================================================

class Sheep(BaseLLMAgent):
    def __init__(self, model):
        super().__init__(model)
        self.add_memory("I want to survive and find food.", 5)

    def step(self):
        self.hunger += 1

        nearby = self.observe_nearby()
        nearby_wolves = sum(isinstance(a, Wolf) for a in nearby)
        nearby_dogs = sum(isinstance(a, Dog) for a in nearby)
        self.fear = nearby_wolves

        if nearby_wolves > 0:
            self.add_memory(f"Saw {nearby_wolves} wolf/wolves nearby.", 9)
        if nearby_dogs > 0:
            self.add_memory("A dog is nearby and may protect me.", 6)
        if self.model.grass.get(self.pos, False):
            self.add_memory("There is grass at my current location.", 7)

        if random.random() < LLM_ACTION_PROBABILITY:
            action, reason = self.ask_for_action(
                role="Sheep",
                objective="Avoid wolves and seek food."
            )
        else:
            if nearby_wolves > 0:
                action = random.choice(["left", "right", "up", "down"])
                reason = "I sense danger and move away."
            elif self.model.grass.get(self.pos, False):
                action = "stay"
                reason = "I found grass and want to eat."
            else:
                action = random.choice(["left", "right", "up", "down"])
                reason = "I am searching for food."

        self.add_memory(f"Decision: {action}. Reason: {reason}", 5)
        self.move_direction(action)

        if self.model.grass.get(self.pos, False):
            self.energy += 4
            self.hunger = max(0, self.hunger - 3)
            self.model.grass[self.pos] = False
            self.add_memory("I ate grass and regained energy.", 8)

        self.energy -= 1

        if random.random() < POST_PROBABILITY:
            self.model.post_to_agentbook(self, self.create_simple_post(reason))

        if self.energy <= 0:
            self.model.post_to_agentbook(self, "I am too weak to continue.")
            self.model.kill_agent(self)


# ==============================================================
# WOLF
# ==============================================================

class Wolf(BaseLLMAgent):
    def __init__(self, model):
        super().__init__(model)
        self.energy = random.randint(10, 18)
        self.add_memory("I am a hunter.", 5)

    def step(self):
        self.hunger += 1

        nearby = self.observe_nearby()
        nearby_sheep = sum(isinstance(a, Sheep) for a in nearby)
        nearby_dogs = sum(isinstance(a, Dog) for a in nearby)
        self.fear = nearby_dogs

        if nearby_sheep > 0:
            self.add_memory(f"I detected {nearby_sheep} sheep nearby.", 9)
        if nearby_dogs > 0:
            self.add_memory(f"I detected {nearby_dogs} dog(s) nearby.", 8)

        if random.random() < LLM_ACTION_PROBABILITY:
            action, reason = self.ask_for_action(
                role="Wolf",
                objective="Hunt sheep and avoid defenders."
            )
        else:
            if nearby_sheep > 0:
                action = random.choice(["left", "right", "up", "down", "stay"])
                reason = "I want to close in on prey."
            else:
                action = random.choice(["left", "right", "up", "down"])
                reason = "I am searching for sheep."

        self.add_memory(f"Decision: {action}. Reason: {reason}", 5)
        self.move_direction(action)

        current_cell = self.model.grid.get_cell_list_contents([self.pos])
        sheep_here = [a for a in current_cell if isinstance(a, Sheep)]

        if sheep_here:
            victim = random.choice(sheep_here)
            self.model.kill_agent(victim)
            self.energy += 6
            self.hunger = max(0, self.hunger - 4)
            self.add_memory("I caught a sheep and fed successfully.", 10)
            reason = "I caught prey."

        self.energy -= 1

        if random.random() < POST_PROBABILITY:
            self.model.post_to_agentbook(self, self.create_simple_post(reason))

        if self.energy <= 0:
            self.model.post_to_agentbook(self, "I have no energy left.")
            self.model.kill_agent(self)


# ==============================================================
# DOG
# ==============================================================

class Dog(BaseLLMAgent):
    def __init__(self, model):
        super().__init__(model)
        self.energy = random.randint(8, 14)
        self.add_memory("My job is to guard sheep.", 6)

    def step(self):
        self.hunger += 1

        nearby = self.observe_nearby()
        nearby_wolves = sum(isinstance(a, Wolf) for a in nearby)
        nearby_sheep = sum(isinstance(a, Sheep) for a in nearby)

        if nearby_wolves > 0:
            self.add_memory(f"I spotted {nearby_wolves} wolf/wolves nearby.", 9)
        if nearby_sheep > 0:
            self.add_memory(f"There are {nearby_sheep} sheep near me.", 7)

        if random.random() < LLM_ACTION_PROBABILITY:
            action, reason = self.ask_for_action(
                role="Dog",
                objective="Protect sheep and pressure wolves."
            )
        else:
            if nearby_wolves > 0:
                action = random.choice(["left", "right", "up", "down"])
                reason = "I want to confront danger."
            else:
                action = random.choice(["left", "right", "up", "down"])
                reason = "I am patrolling the area."

        self.add_memory(f"Decision: {action}. Reason: {reason}", 5)
        self.move_direction(action)

        current_cell = self.model.grid.get_cell_list_contents([self.pos])
        wolves_here = [a for a in current_cell if isinstance(a, Wolf)]

        for wolf in wolves_here:
            wolf.energy -= 3
            self.add_memory("I attacked a wolf to defend the flock.", 9)

        self.energy -= 1

        if random.random() < POST_PROBABILITY:
            self.model.post_to_agentbook(self, self.create_simple_post(reason))

        if self.energy <= 0:
            self.model.post_to_agentbook(self, "I am exhausted from guarding.")
            self.model.kill_agent(self)


# ==============================================================
# FARMER
# ==============================================================

class Farmer(BaseLLMAgent):
    def __init__(self, model):
        super().__init__(model)
        self.energy = random.randint(9, 14)
        self.add_memory("I manage the animals and protect the farm.", 6)

    def step(self):
        self.hunger += 1

        nearby = self.observe_nearby()
        nearby_sheep = sum(isinstance(a, Sheep) for a in nearby)
        nearby_wolves = sum(isinstance(a, Wolf) for a in nearby)
        self.fear = nearby_wolves

        if nearby_wolves > 0:
            self.add_memory(f"Wolves threaten the farm: {nearby_wolves} nearby.", 10)
        if nearby_sheep > 0:
            self.add_memory(f"Sheep need attention: {nearby_sheep} nearby.", 7)

        if random.random() < LLM_ACTION_PROBABILITY:
            action, reason = self.ask_for_action(
                role="Farmer",
                objective="Help sheep and reduce danger."
            )
        else:
            if nearby_wolves > 0:
                action = random.choice(["left", "right", "up", "down"])
                reason = "I need to respond to danger."
            else:
                action = random.choice(["left", "right", "up", "down"])
                reason = "I am checking on the animals."

        self.add_memory(f"Decision: {action}. Reason: {reason}", 5)
        self.move_direction(action)

        current_cell = self.model.grid.get_cell_list_contents([self.pos])

        for a in current_cell:
            if isinstance(a, Sheep):
                a.energy += 2
                a.add_memory("The farmer helped me recover energy.", 7)

        wolves_here = [a for a in current_cell if isinstance(a, Wolf)]
        if wolves_here and random.random() < 0.50:
            removed = random.choice(wolves_here)
            self.model.kill_agent(removed)
            self.add_memory("I removed a wolf threatening the animals.", 10)
            reason = "I dealt with a dangerous wolf."

        self.energy -= 1

        if random.random() < POST_PROBABILITY:
            self.model.post_to_agentbook(self, self.create_simple_post(reason))

        if self.energy <= 0:
            self.model.post_to_agentbook(self, "I need rest after managing the farm.")
            self.model.kill_agent(self)


# ==============================================================
# MODEL
# ==============================================================

class WolfSheepLLMModel(Model):
    def __init__(self, width=GRID_WIDTH, height=GRID_HEIGHT):
        super().__init__()

        self.grid = MultiGrid(width, height, torus=True)
        self.running = True
        self.step_count = 0
        self.agents_list = []

        self.grass = {(x, y): True for x in range(width) for y in range(height)}
        self.agentbook_posts = []

        print(f"Loading HuggingFace model: {HF_MODEL_NAME}")

        device = 0 if torch.cuda.is_available() else -1

        self.generator = pipeline(
            "text-generation",
            model=HF_MODEL_NAME,
            device=device
        )

        print("LLM loaded successfully.")

        for _ in range(INITIAL_SHEEP):
            self.spawn(Sheep(self))
        for _ in range(INITIAL_WOLVES):
            self.spawn(Wolf(self))
        for _ in range(INITIAL_DOGS):
            self.spawn(Dog(self))
        for _ in range(INITIAL_FARMERS):
            self.spawn(Farmer(self))

    def spawn(self, agent):
        self.agents_list.append(agent)
        x = random.randrange(self.grid.width)
        y = random.randrange(self.grid.height)
        self.grid.place_agent(agent, (x, y))

    def kill_agent(self, agent):
        if agent in self.agents_list:
            if agent.pos is not None:
                self.grid.remove_agent(agent)
            self.agents_list.remove(agent)

    def ask_llm(self, prompt: str, max_new_tokens: int = 16) -> str:
        try:
            output = self.generator(
                prompt,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.6,
                top_p=0.9,
                num_return_sequences=1,
                pad_token_id=self.generator.tokenizer.eos_token_id
            )
            text = output[0]["generated_text"]
            if text.startswith(prompt):
                text = text[len(prompt):].strip()
            return text.strip()
        except Exception as e:
            return f"ACTION: stay\nREASON: fallback due to error: {str(e)[:40]}"

    def extract_action(self, reply: str):
        lowered = reply.lower()
        for action in ["up", "down", "left", "right", "stay"]:
            if f"action: {action}" in lowered:
                return action
        for action in ["up", "down", "left", "right", "stay"]:
            if action in lowered:
                return action
        return None

    def extract_reason(self, reply: str) -> str:
        lines = [line.strip() for line in reply.splitlines() if line.strip()]
        for line in lines:
            if line.lower().startswith("reason:"):
                return line.split(":", 1)[1].strip()
        if lines:
            return lines[-1][:80]
        return ""

    def clean_generated_text(self, text: str) -> str:
        text = text.replace("\n", " ").strip()
        while "  " in text:
            text = text.replace("  ", " ")
        text = text.strip(' "\'')
        return text[:MAX_POST_CHARS]

    def post_to_agentbook(self, agent, message: str):
        x, y = agent.pos if agent.pos is not None else (-1, -1)
        clean_msg = self.clean_generated_text(message)
        post = f"Step {self.step_count} - {agent.__class__.__name__} at #loc{x}_{y}: {clean_msg}"
        self.agentbook_posts.append(post)

    def regrow_grass(self):
        for pos in self.grass:
            if not self.grass[pos] and random.random() < 0.08:
                self.grass[pos] = True

    def save_agentbook_html(self, filename="agentbook.html"):
        with open(filename, "w", encoding="utf-8") as f:
            f.write("<html><head><meta charset='utf-8'><title>AgentBook</title>")
            f.write(
                "<style>"
                "body{font-family:Arial,sans-serif;background:#f4f4f4;padding:20px;}"
                "h1{color:#222;}"
                ".post{background:white;padding:12px 14px;margin:10px 0;border-radius:10px;"
                "box-shadow:0 1px 4px rgba(0,0,0,0.08);line-height:1.5;}"
                "</style></head><body>"
            )
            f.write("<h1>AgentBook Feed</h1>")
            for post in self.agentbook_posts:
                f.write(f"<div class='post'>{html.escape(post)}</div>")
            f.write("</body></html>")

    def step(self):
        self.step_count += 1
        random.shuffle(self.agents_list)

        for agent in list(self.agents_list):
            if agent in self.agents_list:
                agent.step()

        self.regrow_grass()

        sheep_alive = any(isinstance(a, Sheep) for a in self.agents_list)
        wolves_alive = any(isinstance(a, Wolf) for a in self.agents_list)

        if not sheep_alive or not wolves_alive:
            self.running = False


# ==============================================================
# MAIN
# ==============================================================

if __name__ == "__main__":
    print("Starting faster LLM-based Mesa simulation...")
    model = WolfSheepLLMModel()

    for step in range(MAX_STEPS):
        if not model.running:
            break
        print(f"Step {step + 1}")
        model.step()
 
    model.save_agentbook_html("agentbook.html")
    print("Simulation finished.")
    print("Saved: agentbook.html")