# RoboGuard AI - notes for Claude Code

Python 3.12, Windows 11, PowerShell, `.venv`, CPU-only PyTorch. Do not assume CUDA.

## Rules that must never be broken
1. STOP always has the highest priority.
2. The safety controller must not import anything from agent/ or vision/ (tests scan this).
3. Unknown or invalid sensor readings are never safe.
4. The agent and decision engine only propose. The robot obeys only a SafetyVerdict.
5. Every movement goes through control_cycle(), which calls SafetyController.review().
6. Bounding-box size is not a distance. Detection alone is not collision avoidance.
7. Never describe the simulation as physical robot testing.
8. Hardware (Arduino) stays optional.

## Working style
- One roadmap day at a time. Do not skip ahead.
- Small steps, a feature branch per day, conventional commit messages, add files by name.
- Do not overwrite existing files unless asked. Do not change unrelated files.
- Tests must run without a webcam: use fake cameras, fake detectors and fake models.
- Measure performance; do not claim real-time without numbers.

## Commands
- All tests: `python -m pytest tests -q`
- Full chain, no webcam: `python main.py --demo`
- Full chain, webcam: `python main.py`
- Dashboard: `streamlit run app.py`