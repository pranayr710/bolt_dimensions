#!/bin/bash
# Final Metrology Visual Report Script

echo "------------------------------------------------"
echo "🎨 GENERATING VISUAL AUDIT REPORTS (PNG)"
echo "------------------------------------------------"

# Ensure Python path is correct
export PYTHONPATH=$PYTHONPATH:.

# Run the Visual Renderer
./venv/bin/python3 scratch/render_full_audit.py

echo "------------------------------------------------"
echo "✅ VISUAL REPORTS SAVED TO scratch/ FOLDER"
echo "------------------------------------------------"
