import argparse
from collections import defaultdict
import json
import os

LANG_MAP = {
    "cs": "ces_Latn",
    "da": "dan_Latn",
    "de": "deu_Latn",
    "el": "ell_Grek",
    "en": "eng_Latn",
    "fi": "fin_Latn",
    "ga": "gle_Latn",
    "hu": "hun_Latn",
    "pt": "por_Latn",
    "ro": "ron_Latn",
    "sr": "srp_Latn",
    "sv": "swe_Latn",
    "uk": "ukr_Cyrl",
}

def generate_yaml_files(pairs, base_name, output_dir="."):
    """
    Generate YAML files for given (lang, domain) pairs.

    Args:
        pairs (list of tuple): List of (lang, domain) pairs.
        output_dir (str): Directory where YAML files will be saved.
    """
    os.makedirs(output_dir, exist_ok=True)

    template = (
        "include: _{base_name}.yaml\n\n"
        "task: {base_name}_{domain}_{mappedlang}\n\n"
        "process_docs: !function utils.process_{base_name}_{domain}_{lang}\n"
        "fewshot_config:\n"
        "   sampler: first_n\n"
        "   samples: !function utils.list_fewshot_samples_{domain}_{lang}\n"
        "   fewshot_delimiter: \"\\n\\n---\\n\\n\""
    )

    for lang, domain in pairs:
        content = template.format(lang=lang, domain=domain, base_name=base_name, mappedlang=LANG_MAP[lang])
        filename = f"{base_name}_{domain}_{LANG_MAP[lang]}.yaml"
        filepath = os.path.join(output_dir, filename)

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)

        print(f"Generated: {filepath}")


def write_group_yaml(group_name, tasks, output_dir):
    """Write a single task group YAML file."""
    task_lines = "\n".join(f"  - {task}" for task in tasks)
    content = f"group: {group_name}\ntask:\n{task_lines}\n"
    filepath = os.path.join(output_dir, f"{group_name}.yaml")

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)

    print(f"Generated group: {filepath}")


def generate_group_yaml_files(pairs, base_name, output_dir="."):
    """
    Generate task group YAML files:
      - Per-language groups: {base_name}_{lang}.yaml
      - Per-domain groups: {base_name}_domain_{domain}.yaml
      - Top-level group: {base_name}.yaml (references per-language groups)
    """
    os.makedirs(output_dir, exist_ok=True)

    by_lang = defaultdict(list)
    by_domain = defaultdict(list)

    for lang, domain in pairs:
        task_name = f"{base_name}_{domain}_{LANG_MAP[lang]}"
        by_lang[lang].append(task_name)
        by_domain[domain].append(task_name)

    lang_groups = []
    for lang, tasks in sorted(by_lang.items()):
        group_name = f"{base_name}_{LANG_MAP[lang]}"
        write_group_yaml(group_name, tasks, output_dir)
        lang_groups.append(group_name)

    for domain, tasks in sorted(by_domain.items()):
        group_name = f"{base_name}_domain_{domain}"
        write_group_yaml(group_name, tasks, output_dir)

    if lang_groups:
        write_group_yaml(base_name, lang_groups, output_dir)


def save_pairs_json(pairs, output_path):
    """Save the sorted list of unique (lang, domain) pairs to a JSON file."""
    parent_dir = os.path.dirname(output_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    payload = [(lang, domain) for lang, domain in pairs]
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)

    print(f"Generated: {output_path}")


def load_pairs_from_file(dataset_file):
    with open(dataset_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    return sorted({(x["lang"], x["domain"]) for x in data})


def load_pairs_from_hf(repo_id, config=None, split=None, data_file=None):
    try:
        from datasets import DatasetDict, load_dataset
    except ImportError as e:
        raise ImportError(
            "The 'datasets' package is required for --hf_repo. "
            "Install it with: pip install datasets"
        ) from e

    dataset = load_dataset(
        repo_id,
        name=config,
        split=split,
        data_files=data_file,
    )

    pairs = set()
    if isinstance(dataset, DatasetDict):
        for split_data in dataset.values():
            pairs.update((x["lang"], x["fileid"].split("/")[1]) for x in split_data)
    else:
        pairs.update((x["lang"], x["fileid"].split("/")[1]) for x in dataset)

    return sorted(pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate task YAMLs, task group YAMLs, and a JSON pair list."
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=".",
        help="Directory to save generated YAML files.",
    )
    parser.add_argument(
        "--pairs_output",
        type=str,
        default=None,
        help="Path to save the JSON list of pairs (defaults to <output_dir>/pairs.json).",
    )
    parser.add_argument(
        "--dataset_file",
        type=str,
        default=None,
        help="Path to the local JSON dataset file (used when --hf_repo is not set).",
    )
    parser.add_argument(
        "--hf_repo",
        type=str,
        default="ufal/sensemaking-2026",
        help="Optional Hugging Face dataset repo ID (e.g. 'org/dataset-name').",
    )
    parser.add_argument(
        "--hf_config",
        type=str,
        default=None,
        help="Optional Hugging Face dataset config/subset name.",
    )
    parser.add_argument(
        "--hf_split",
        type=str,
        default=None,
        help="Optional split to load (e.g. 'train', 'validation'). Loads all splits if omitted.",
    )
    parser.add_argument(
        "--hf_data_file",
        type=str,
        default=None,
        help="Optional specific file inside the Hugging Face repo (e.g. 'dev.rubric.json').",
    )

    args = parser.parse_args()

    if args.hf_repo:
        pairs = load_pairs_from_hf(
            repo_id=args.hf_repo,
            config=args.hf_config,
            split=args.hf_split,
            data_file=args.hf_data_file,
        )
    else:
        pairs = load_pairs_from_file(args.dataset_file)

    print("final_pairs", pairs)
    generate_yaml_files(pairs, base_name="rubric_rating", output_dir=args.output_dir)
    generate_yaml_files(pairs, base_name="rubric_rating_yesno", output_dir=args.output_dir)
    generate_group_yaml_files(pairs, base_name="rubric_rating", output_dir=args.output_dir)
    generate_group_yaml_files(pairs, base_name="rubric_rating_yesno", output_dir=args.output_dir)

    pairs_output_path = args.pairs_output or os.path.join(args.output_dir, "pairs.json")
    save_pairs_json(pairs, pairs_output_path)