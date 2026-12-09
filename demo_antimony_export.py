"""Show explicit-kinetics Antimony exports for both Milestone 3 examples."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from antimony_export import save_antimony
from model_parser import parse_model

for model_filename in ("v2_three_reactions.txt", "sauro_six_reactions.txt"):
    model = parse_model((ROOT / "examples" / model_filename).read_text(encoding="utf-8"))
    outfile = ROOT / "output" / (Path(model_filename).stem + "_explicit.ant")
    save_antimony(model, outfile)
    print(f"\n{model_filename} -> {outfile}")
    print(outfile.read_text(encoding="utf-8"))
