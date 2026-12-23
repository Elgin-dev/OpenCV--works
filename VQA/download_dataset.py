from huggingface_hub import snapshot_download
from pathlib import Path

dataset_dir = Path(
    "/home/elgin-dev/project/VAQ/dataset/CLEVR_sample_500_fixed"
)

dataset_path = snapshot_download(
    repo_id="maujim/CLEVR_sample_500",
    repo_type="dataset",
    local_dir=str(dataset_dir)
)

print("Dataset downloaded successfully!")
print("Location:", dataset_path)

# Verify question JSON
que_path = dataset_dir / "questions" / "CLEVR_val_questions.json"

print("Question file exists:", que_path.is_file())
print("Is symlink:", que_path.is_symlink())