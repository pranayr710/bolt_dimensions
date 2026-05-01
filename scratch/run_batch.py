import os
import sys
sys.path.append('.')
from engine import MetrologyEngine

results = []
uploads_dir = 'uploads'

for f in sorted(os.listdir(uploads_dir)):
    if f.endswith('.bmp'):
        image_path = os.path.join(uploads_dir, f)
        e = MetrologyEngine(image_path)
        e.analyze()
        results.append(f"{f}: {'PASS' if e.passed else 'FAIL'}")
        
        # Log specific details for failures
        if not e.passed:
            fails = [d['metric'] for d in e.qc_details if d['status'] == 'FAIL']
            results[-1] += f" (Fails: {', '.join(fails)})"

with open('scratch/batch_results.txt', 'w') as f_out:
    f_out.write('\n'.join(results))
