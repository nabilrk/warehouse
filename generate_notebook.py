import json
import os

files_to_write = [
    'env/grid.py',
    'env/target.py',
    'env/agent.py',
    'env/warehouse.py',
    'ppo/ppo.py',
    'ppo/nn_model.py',
    'arguments.py',
    'main.py'
]

cells = []

# Cell 1: Mount Google Drive
cells.append({
    "cell_type": "code",
    "metadata": {},
    "execution_count": None,
    "outputs": [],
    "source": [
        "from google.colab import drive\n",
        "drive.mount('/content/drive')"
    ]
})

# Cell 2: Setup directory and install dependencies
cells.append({
    "cell_type": "code",
    "metadata": {},
    "execution_count": None,
    "outputs": [],
    "source": [
        "!pip install pettingzoo pygame\n",
        "!mkdir -p /content/drive/MyDrive/WarehouseRL/env\n",
        "!mkdir -p /content/drive/MyDrive/WarehouseRL/ppo\n",
        "!touch /content/drive/MyDrive/WarehouseRL/env/__init__.py\n",
        "!touch /content/drive/MyDrive/WarehouseRL/ppo/__init__.py"
    ]
})

# Code cells for each file
for filepath in files_to_write:
    with open(filepath, 'r') as f:
        content = f.read()
    
    source = [f"%%writefile /content/drive/MyDrive/WarehouseRL/{filepath}\n"] + [line + "\n" for line in content.split('\n')]
    source[-1] = source[-1].rstrip('\n')
    
    cells.append({
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": source
    })

# Instruction Markdown
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "### Run Training\n",
        "Execute the cell below to start the 10 million timestep training run! Because we are running it from Google Drive, the `ann.pth` weights will be safely saved in your Drive even if the session disconnects."
    ]
})

# Run cell
cells.append({
    "cell_type": "code",
    "metadata": {},
    "execution_count": None,
    "outputs": [],
    "source": [
        "%cd /content/drive/MyDrive/WarehouseRL\n",
        "!python main.py --train --width 10 --height 10 --num_agents 4 --total-timesteps 10000000 --pos_mode 1"
    ]
})

notebook = {
    "cells": cells,
    "metadata": {
        "colab": {
            "name": "Warehouse_RL_Training.ipynb",
            "provenance": []
        },
        "kernelspec": {
            "display_name": "Python 3",
            "name": "python3"
        },
        "language_info": {
            "name": "python"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 0
}

with open('Warehouse_RL_Training.ipynb', 'w') as f:
    json.dump(notebook, f, indent=2)

print("Notebook updated successfully!")
