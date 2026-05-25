# Deep Reinforcement Learning Tournament Agents for SuperTuxKart Soccer 🏎️⚽🤖

A comprehensive Deep Reinforcement Learning (RL) implementation and tournament framework designed to train, evaluate, and compete high-performance autonomous agents in a 3D kart soccer environment (SuperTuxKart). This repository hosts several deep RL architectures—including Convolutional Neural Network (CNN) vision agents and state-based Proximal Policy Optimization (PPO) models—and features a tournament orchestrator to pit teams of agents against one another.

---

## 🌟 Key Capabilities & Features

*   **Pioneering Deep RL Agent Architectures**: Implements multiple autonomous driving and soccer-striking agent modules named in honor of deep learning pioneers:
    *   **`geoffrey_agent` & `yann_agent`**: Base-line policy and heuristic control agents.
    *   **`yoshua_agent` & `jurgen_agent`**: High-performance state-based controllers.
    *   **`image_agent` (Vision-Based)**: Implements a PyTorch CNN architecture that transforms raw camera image matrices into action predictions (steering, acceleration, braking) by predicting normalized screen coordinates of the ball.
    *   **`state_agent` (PPO/DQN-Based)**: Employs state feedback vectors (kart location, velocity, ball projection) mapped to a custom PPO (Proximal Policy Optimization) actor-critic neural network.
*   **Advanced Image coordinate Projection**: Uses 3D projective transformations (`utils_t2.py`) to map ball coordinates from 3D world space into 2D camera viewport screens, serving as labels for vision-based network training.
*   **Multi-Agent Tournament Orchestrator**: High-throughput parallel match runner (`runner_t2.py` and `grader.py`) executing complete 2v2 kart soccer matches, tracking game states, scoring, and outputting game logs.
*   **Operational Staging Protections**: Strict `.gitignore` definitions to completely exclude PyCharm workspace metadata, large model parameter dumps (`.pkl`), heavy dataset ZIPs, and video rendering caches, ensuring a lightweight and clean source repository.

---

## 📂 Repository Structure

*   [`runner_t2.py`](file:///C:/Users/Prashant/Documents/AI/Code/final_tournament/runner_t2.py): Main orchestrator executing parallel tournament matches between selected agent modules.
*   [`utils_t2.py`](file:///C:/Users/Prashant/Documents/AI/Code/final_tournament/utils_t2.py): Geometry, camera projection, coordinate normalization, and visual game recorder utilities.
*   [`image_agent/`](file:///C:/Users/Prashant/Documents/AI/Code/final_tournament/image_agent): Convolutional neural network vision agents implementing `dense_transforms` and PyTorch model loading.
*   [`state_agent/`](file:///C:/Users/Prashant/Documents/AI/Code/final_tournament/state_agent): State-based Reinforcement Learning agents implementing actor-critic PPO backbones.
*   [`grader/`](file:///C:/Users/Prashant/Documents/AI/Code/final_tournament/grader): Evaluation modules scoring agent driving, striking, and team behaviors.
*   [`.gitignore`](file:///C:/Users/Prashant/Documents/AI/Code/final_tournament/.gitignore): Project security shield keeping training datasets and model parameters local.

---

## ⚙️ Configuration & Setup

### 1. Installation
Install PyTorch and core deep learning packages:
```bash
pip install -r requirements.txt
```

### 2. Running a Tournament Match
To run a local match between the state-based PPO agent and a vision-based CNN agent:
```bash
python runner_t2.py state_agent image_agent
```

### 3. Evaluating Agents
To evaluate your agent using the local grader:
```bash
python -m grader your_agent_name
```
