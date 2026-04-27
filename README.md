# PinballBot: AI for 3D Pinball Space Cadet

A tool to automate the classic Windows **3D Pinball: Space Cadet**. It uses computer vision and reinforcement learning to play the game automatically.

The project is split into vision tools and player logic.

---

## 🚀 Features

- **Ball Tracking:** Uses **YOLOv8** or classic Hough Transform algorithms.
- **Reinforcement Learning:** Uses **PPO** for real-time training.
- **Inputs:** Processes ball coordinates and visual motion masks.
- **Modular Structure:** Separate tools for data collection, detector training, and playing.
- **Manual Recording:** Capture human play to bootstrap the agent.

---

## 🕹️ Controls

Bot keys:
- **[Space]**: Plunger
- **[Z]**: Left Flipper
- **[X]**: Right Flipper

---

## 🛠️ Project Structure

Code structure:

### 👁️ Perception (`image_recog/` & `tools/`)
Vision logic.
- `tools/train_detector.py`: YOLOv8 training script.
- `tools/collect_data.py`: Frame scraper for annotation.
- `image_recog/nn_ball_tracking.py`: Neural-based tracker.

### 🧠 Agent (`player/`)
Player logic.
- `player/ppo.py`: PPO training loop.
- `player/agent.py`: Agent decision logic.
- `player/input_controller.py`: Keyboard simulation hooks.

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

# AI Play
python main.py --mode play --tracker nn

# Train RL agent
python main.py --mode train --tracker nn
```

> **Note:** Set the game path in `main.py` or use `--exe-path`.

---

## 📈 Status
Portfolio project on standby. Core features work, but RL rewards need more tuning for better scores.

*Planned: Linux compatibility and OCR score reading.*
