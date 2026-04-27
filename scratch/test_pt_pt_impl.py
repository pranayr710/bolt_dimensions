import sys
import os
sys.path.append(os.getcwd())
try:
    from engine import MetrologyEngine
    print("Import successful")
    # Test a simple measurement
    # We need a dummy image or a real one. Let's try to find one in uploads.
    imgs = os.listdir('uploads')
    if imgs:
        engine = MetrologyEngine(os.path.join('uploads', imgs[0]))
        if engine.analyze():
            dist = engine.measure_pt_pt(100, 200)
            print(f"PT-PT Distance: {dist}")
        else:
            print("Analysis failed")
    else:
        print("No images in uploads to test with")
except Exception as e:
    print(f"Error: {e}")
