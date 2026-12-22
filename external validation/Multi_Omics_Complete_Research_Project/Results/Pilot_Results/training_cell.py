
# CELL 29: Reproduce Original Experiment

from pathlib import Path
import runpy

script_path = Path(
    "/content/pilot_backup/results/training_cell.py"
)

original_code = script_path.read_text()

# Use a separate directory to preserve previous results
original_code = original_code.replace(
    "/content/external_pilot_results",
    "/content/external_pilot_rerun_results"
)

original_code = original_code.replace(
    "/content/external_validation_pilot_backup.zip",
    "/content/external_validation_pilot_rerun.zip"
)

rerun_script = Path("/content/rerun_training.py")

rerun_script.write_text(original_code)

runpy.run_path(str(rerun_script), run_name="__main__")