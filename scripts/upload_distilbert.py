"""Upload the fine-tuned DistilBERT folder to the Hugging Face Hub.

    pip install huggingface_hub
    huggingface-cli login            # paste a token with write access
    python scripts/upload_distilbert.py --repo <your-username>/goemotions-distilbert-6class

Then run the app with:  DISTILBERT_PATH=<your-username>/goemotions-distilbert-6class python app.py
"""
import argparse

from huggingface_hub import HfApi

parser = argparse.ArgumentParser()
parser.add_argument("--repo", required=True, help="e.g. samaaossama/goemotions-distilbert-6class")
parser.add_argument("--folder", default="artifacts/distilbert")
args = parser.parse_args()

api = HfApi()
api.create_repo(args.repo, repo_type="model", exist_ok=True)
api.upload_folder(folder_path=args.folder, repo_id=args.repo, repo_type="model",
                  ignore_patterns=["training_args.bin"])
print(f"Done: https://huggingface.co/{args.repo}")
