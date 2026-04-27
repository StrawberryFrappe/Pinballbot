# PinballBot: AI for 3D Pinball Space Cadet

A tool to automate the classic Windows **3D Pinball: Space Cadet**. It uses computer vision and reinforcement learning to play the game automatically.

The project is split into vision tools and player logic.

---

## 🧠 Architecture: The 4-Block Pipeline

The agent utilizes a multi-modal "late-fusion" architecture to understand the game state:

```mermaid
graph TD
    subgraph "Perception (Sensors)"
        B1[Block 1: YOLO v8]
        B2[Block 2: Diff Mask]
    end

    subgraph "Agent (Decision)"
        B3[Block 3: State Branch - MLP]
        B4[Block 4: Vision Branch - CNN]
        FUSE[Decision Head - Late Fusion]
        ACT[Actor - Decisions]
        CRI[Critic - Value]
    end

    B1 -- "Ball Coordinates" --> B3
    B2 -- "Motion & Lighting" --> B4
    B3 --> FUSE
    B4 --> FUSE
    FUSE --> ACT
    FUSE --> CRI
```

- **Block 1 (YOLO v8):** Extracts $(x, y)$ coordinates, velocity, and acceleration of the ball.
- **Block 2 (Diff Mask):** A visual temporal difference frame capturing lighting patterns and table motion.
- **Block 3 (State Branch):** An MLP that encodes the YOLO tracker data.
- **Block 4 (Vision Branch):** A CNN that learns to "see" lighting-based scoring opportunities from the diff mask.
- **Decision Head:** Fuses both streams to predict the optimal action and estimate the state value (Critic).

---

## 🚀 Features

- **Ball Tracking:** Uses **YOLOv8** for high-precision spatial tracking.
- **Reinforcement Learning:** Uses **PPO** with GAE for long-term credit assignment (handling delayed rewards).
- **Inputs:** Hybrid fusion of ball coordinates and visual motion masks.
- **Modular Structure:** Strict vertical hierarchy (Perception → Decision → Action).
- **Manual Recording:** Capture human play to bootstrap the agent via Behavior Cloning.

---

## 🕹️ Controls

Bot keys:
- **[Space]**: Plunger
- **[Z]**: Left Flipper
- **[X]**: Right Flipper

---

## 🛠️ Project Structure

### 👁️ Perception (`image_recog/`)
- `nn_ball_tracking.py`: YOLOv8-based tracker (Block 1).
- `image_processing.py`: Region isolation and diff mask generation (Block 2).

### 🧠 Agent (`player/`)
- `ppo_agent.py`: Unified agent implementing the 4-block decision logic.
- `model.py`: Multi-modal neural network definitions.
- `ppo.py`: PPO training loop and reward shaping.

---

## 🚦 Getting Started

### Prerequisites
- Windows OS (Linux support via WINE is planned).
- Python 3.10+.
- GPU recommended for training and playing.

### Installation
1. Clone the repo.
2. Create a venv:
   ```bash
   python -m venv .venv
   source .venv/scripts/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Execution
```bash
# Watch ball tracking
python main.py --mode watch --tracker nn

# AI Play (Inference)
python main.py --mode play --tracker nn

# Train RL agent
python main.py --mode train --tracker nn
```

---

## 🐧 Linux Support

PinballBot is platform-agnostic. To run it on Linux:

### 1. The Game (Native Port)
Do not use Wine for the best experience. Instead, install the **Space Cadet SDL2 Port**:
- **Flatpak:** `flatpak install flathub com.github.k4zmu2a.spacecadetpinball`
- **Manual:** Follow [k4zmu2a/SpaceCadetPinball](https://github.com/k4zmu2a/SpaceCadetPinball) instructions.
- **Assets:** Copy `PINBALL.DAT` and other assets from your Windows install to the game's data folder.

### 2. The Bot
The bot uses `pyautogui` and `pygetwindow` for cross-platform compatibility.
```bash
# Search for the native port window
python main.py --mode play --title "Space Cadet"
```

---

## 📈 Status
Portfolio project on standby. Core features work, but RL rewards need more tuning for better scores.

*Platform-agnostic refactor complete: Supports Windows & Linux.*
