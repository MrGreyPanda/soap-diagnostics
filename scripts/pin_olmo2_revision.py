"""Inspect allenai/OLMo-2-0425-1B Hugging Face refs and pin pre-cooldown stage1 revision."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from huggingface_hub import hf_hub_download, list_repo_refs


def parse_step_tokens(branch_name: str) -> tuple[int, float] | None:
    match = re.match(r"^stage1-step(\d+)-tokens([0-9.]+)B$", branch_name)
    if not match:
        return None
    return int(match.group(1)), float(match.group(2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default="allenai/OLMo-2-0425-1B")
    parser.add_argument("--out-json", default="configs/olmo2_1b_pinned_ref.json")
    args = parser.parse_args()

    refs = list_repo_refs(args.repo_id)
    stage1_branches = []
    for branch in refs.branches:
        parsed = parse_step_tokens(branch.name)
        if parsed is not None:
            step, tokens_b = parsed
            stage1_branches.append(
                {
                    "branch": branch.name,
                    "step": step,
                    "tokens_B": tokens_b,
                    "target_commit": branch.target_commit,
                }
            )
    stage1_branches.sort(key=lambda x: x["step"])

    if not stage1_branches:
        raise RuntimeError(f"No stage1-step*-tokens*B branches found for {args.repo_id}")

    latest_stage1 = stage1_branches[-1]
    config_path = hf_hub_download(
        repo_id=args.repo_id,
        filename="config.json",
        revision=latest_stage1["branch"],
    )
    with open(config_path, "r", encoding="utf-8") as f:
        config_data = json.load(f)

    payload = {
        "repo_id": args.repo_id,
        "pinned_stage1": latest_stage1,
        "num_stage1_branches": len(stage1_branches),
        "stage1_tail_branches": stage1_branches[-5:],
        "model_config": {
            "model_type": config_data.get("model_type"),
            "hidden_size": config_data.get("hidden_size"),
            "intermediate_size": config_data.get("intermediate_size"),
            "num_hidden_layers": config_data.get("num_hidden_layers"),
            "num_attention_heads": config_data.get("num_attention_heads"),
            "num_key_value_heads": config_data.get("num_key_value_heads"),
            "vocab_size": config_data.get("vocab_size"),
            "tie_word_embeddings": config_data.get("tie_word_embeddings"),
            "rms_norm_eps": config_data.get("rms_norm_eps"),
            "rope_theta": config_data.get("rope_theta"),
            "max_position_embeddings": config_data.get("max_position_embeddings"),
        },
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
