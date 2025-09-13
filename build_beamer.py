import subprocess
import sys
import os

if len(sys.argv) != 2:
    print("Usage: python build_beamer.py tensor_and_derivative")
    sys.exit(1)

basename = sys.argv[1]

# Change to the target directory first
original_dir = os.getcwd()
target_dir = os.path.join(original_dir, basename)

if not os.path.exists(target_dir):
    print(f"Error: Directory '{basename}' does not exist")
    sys.exit(1)

os.chdir(target_dir)

# Now use relative paths since we're in the target directory
notebook = "slide.ipynb"
md_file = "slide.md"
pdf_file = "slide.pdf"

try:
    # Step 1: Convert notebook to markdown
    print(f"[1/3] Converting {notebook} -> {md_file}")
    subprocess.run(["jupyter", "nbconvert", notebook, "--to", "markdown"], check=True)
    
    # Step 2: Replace <+> with \pause
    print(f"[2/3] Replacing <+> with \\pause in {md_file}")
    with open(md_file, "r", encoding="utf-8") as f:
        content = f.read()
    
    content = content.replace("<+>", "\\pause\n")
    
    with open(md_file, "w", encoding="utf-8") as f:
        f.write(content)
    
    # Step 3: Convert Markdown to Beamer PDF
    print(f"[3/3] Converting {md_file} -> {pdf_file} using Pandoc")
    subprocess.run([
        "pandoc",
        md_file,
        "-t", "beamer",
        "-o", pdf_file,
        "--pdf-engine=xelatex"
    ], check=True)
    
    print(f"Done! Output PDF: {pdf_file}")

finally:
    # Always return to the original directory
    os.chdir(original_dir)