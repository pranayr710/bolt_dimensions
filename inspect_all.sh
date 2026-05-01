#!/bin/bash
# Final Metrology Master Script

echo "------------------------------------------------"
echo "🚀 STARTING COMPLETE DIMENSIONAL ANALYSIS"
echo "------------------------------------------------"

# Ensure Python path is correct
export PYTHONPATH=$PYTHONPATH:.

# Run the Data Audit
./venv/bin/python3 -c "from scratch.run_proper_audit import run_proper_audit; run_proper_audit()"

echo "------------------------------------------------"
echo "✅ ANALYSIS COMPLETE"
echo "------------------------------------------------"
