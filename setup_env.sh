#!/bin/bash

# Setup script for Room Occupancy project

echo "Setting up Python environment for Room Occupancy project..."

# Install python3-venv if not available
if ! python3 -m venv --help > /dev/null 2>&1; then
    echo "python3-venv not found. Installing..."
    echo "Please run: sudo apt install python3.11-venv"
    echo "Then re-run this script."
    exit 1
fi

# Create virtual environment
echo "Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install requirements
echo "Installing requirements..."
pip install -r requirements.txt

echo "Setup complete!"
echo "To activate the environment in the future, run: source venv/bin/activate"