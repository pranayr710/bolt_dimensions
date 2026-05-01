import os
import sys
from PIL import Image, ImageDraw, ImageFont

# Import the logic from our analysis script
sys.path.append('/home/meghapranay/bolt_dimensions-main_alldimensinosmeasured/bolt_dimensions-main/scratch')
from single_image_analysis import run_analysis

def create_comparison_report(results, out_path):
    """Combine reports from multiple images into a side-by-side comparison"""
    # Create a large canvas
    canvas_w, canvas_h = 3000, 2400
    canvas = Image.new('RGB', (canvas_w, canvas_h), (30, 30, 30))
    
    try: 
        font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 60)
        font_lbl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 40)
    except: font_title = font_lbl = ImageFont.load_default()
    
    draw = ImageDraw.Draw(canvas)
    draw.text((canvas_w//2 - 400, 50), "METROLOGY CONFORMANCE AUDIT", fill=(255, 255, 255), font=font_title)
    
    col_w = canvas_w // 2
    for i, (name, res) in enumerate(results.items()):
        report_path = f"{res['prefix']}_report.jpg"
        if os.path.exists(report_path):
            img = Image.open(report_path)
            img.thumbnail((col_w - 100, 2000))
            canvas.paste(img, (i * col_w + 50, 200))
            
            # Draw Labels
            lbl_y = 200 + img.size[1] + 50
            draw.text((i * col_w + 100, lbl_y), f"SAMPLE: {name}", fill=(255, 255, 0), font=font_lbl)
            draw.text((i * col_w + 100, lbl_y + 60), f"LENGTH: {res['length']:.2f} mm", fill=(255, 255, 255), font=font_lbl)
            draw.text((i * col_w + 100, lbl_y + 120), f"STATUS: {res['status']}", fill=(0, 255, 0) if "OK" in res['status'] else (255, 0, 0), font=font_lbl)

    canvas.save(out_path)
    print(f"Comparison report saved to: {out_path}")

if __name__ == "__main__":
    out_dir = "/home/meghapranay/bolt_dimensions-main_alldimensinosmeasured/bolt_dimensions-main/output_analysis"
    os.makedirs(out_dir, exist_ok=True)
    
    samples = {
        "PERFECT (Reference)": "/home/meghapranay/bolt_dimensions-main_alldimensinosmeasured/bolt_dimensions-main/testcases/Pic_2026_03_31_143103_1.bmp",
        "NG SAMPLE (Defective)": "/home/meghapranay/bolt_dimensions-main_alldimensinosmeasured/bolt_dimensions-main/HEAD-A/260418_190754_0000001308_HEAD-A_NG.bmp"
    }
    
    all_results = {}
    for name, path in samples.items():
        prefix = f"{out_dir}/{name.replace(' ', '_').lower()}"
        res = run_analysis(path, prefix)
        if res:
            res["prefix"] = prefix
            all_results[name] = res
            
    create_comparison_report(all_results, f"{out_dir}/side_by_side_audit.jpg")
