#!/bin/bash

# Quick launcher for ECL training
# Usage: ./start_ecl_training.sh

cd /home/b220/share/user/wld/project/Temporal-Extrapolation-Networks

# Check if screen session exists
if screen -list | grep -q "tswin"; then
    echo "Screen session 'tswin' already exists"
    echo "Attaching to existing session..."
    screen -r tswin
else
    echo "Creating new screen session 'tswin'..."
    screen -dmS tswin
    sleep 1

    echo "Starting ECL training in screen session..."
    screen -S tswin -X stuff "cd /home/b220/share/user/wld/project/Temporal-Extrapolation-Networks\n"
    screen -S tswin -X stuff "bash scripts/long_term_forecast/ECL_script/DConv_v10b_v10c_ECL.sh\n"

    echo ""
    echo "✓ Training started in background"
    echo ""
    echo "Commands:"
    echo "  screen -r tswin          # Attach to session"
    echo "  screen -ls               # List sessions"
    echo "  Ctrl+A, D                # Detach from session"
    echo ""
    echo "Monitor progress:"
    echo "  ls -lt results/ | head   # Check latest results"
fi
