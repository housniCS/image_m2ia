# Diffusion generative models — course material

## Slides
- `slides.pdf`: the slides, to read (main slides and, after each of them, its optional “details” slides).
- `course/`: the interactive version, with the live demos. It needs Python with PyTorch:

      cd course
      pip install -r requirements.txt
      python python/server.py          # then open http://localhost:8000 in a browser

  Navigation: → / ← main path, ↓ optional details, Space everything. The ▶ buttons run the models
  (trained weights are in `course/checkpoints/`; MNIST is downloaded on first use, 11 MB).

## Practical session (`tp/`)
- `tp_diffusion.pdf`: the subject.
- `tp_train.py`: training script, run in a terminal. `tp_diffusion.ipynb`: analysis notebook.
- `tp_common.py`: provided code (nothing to write there). `pretrained/`: models used in the session.

      cd tp
      pip install torch torchvision matplotlib jupyter
      python tp_train.py --minutes 10 --out model_a.pt
      jupyter notebook tp_diffusion.ipynb
      python tp_train.py --reflow model_a.pt --minutes 6 --out model_b.pt     # Part 4

  Without a GPU the instructions are the same (the training budget is a fixed time).
  `TP_DATA=/path/to/data` reuses an existing MNIST copy instead of downloading it.
