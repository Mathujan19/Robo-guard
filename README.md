# RoboGuard AI

**An AI-powered robotics and computer vision project.**

RoboGuard AI is a Python-based project that brings together artificial intelligence, computer vision, robotics, and simulation components in a modular application architecture.

The project includes dedicated modules for vision processing, AI agents, robotics functionality, simulation, and dashboard interfaces.

> **Project status:** Under Development

## Project Structure

```text
RoboGuard-AI/
│
├── agent/              # AI agent components
├── config/             # Application configuration
├── dashboard/          # Dashboard interface
├── models/             # AI model components
├── robotics/           # Robotics functionality
├── simulation/         # Simulation components
├── tests/              # Project tests
├── vision/             # Computer vision components
│
├── app.py              # Application entry point
├── main.py             # Main execution module
├── requirements.txt    # Python dependencies
├── sample_320.jpg      # Sample image
├── yolov8n.pt           # YOLOv8 model weights
├── README.md
└── .gitignore
```

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core development |
| YOLOv8 | Object detection model |
| Computer Vision | Visual processing |
| AI Agents | Agent-based components |
| Robotics | Robotics functionality |
| Simulation | Simulation environment |

## Getting Started

Follow these instructions to configure RoboGuard AI on your local machine.

### 1. Prerequisites

Make sure you have installed:

- Python 3.10 or a compatible version
- Git
- Visual Studio Code (recommended)
- pip package manager

### 2. Clone the Repository

```bash
git clone https://github.com/Mathujan19/Robo-guard.git
```

Navigate into the project directory:

```bash
cd Robo-guard
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\activate
```

For Linux/macOS:

```bash
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Run the Application

The project contains both `app.py` and `main.py`.

Check their implementation to identify the intended application entry point before running.

Possible commands:

```bash
python main.py
```

or

```bash
python app.py
```

## AI Model

The project includes YOLOv8 nano model weights:

```text
yolov8n.pt
```

YOLOv8 is an object detection model that can be used for visual recognition tasks.

The model's actual integration and supported detection classes depend on the implementation in the `vision/` and `models/` modules.

## Development

To contribute to the project:

1. Clone the repository.
2. Create a separate feature branch.
3. Implement your changes.
4. Run the available tests.
5. Submit a pull request.

Example:

```bash
git checkout -b feature/new-feature
```

## Running Tests

Run the project's tests using:

```bash
pytest
```

Make sure the required testing dependencies are installed.

## Contributing

Contributions, suggestions, and improvements are welcome.

When contributing:

- Keep the code modular and maintainable.
- Follow Python coding conventions.
- Add tests for new functionality.
- Document significant changes.
## 📜 License

Copyright © 2026 V MATHUJAN.

This project is licensed under the **Creative Commons
Attribution-NonCommercial-NoDerivatives 4.0 International
(CC BY-NC-ND 4.0)** License.

You may share this project for non-commercial purposes
with appropriate attribution.

Commercial use and redistribution of modified versions
are not permitted without additional permission.

For details, see the LICENSE file.

## License

License information will be added once the project license is selected.

---

**RoboGuard AI**  
GitHub: https://github.com/Mathujan19/Robo-guard
