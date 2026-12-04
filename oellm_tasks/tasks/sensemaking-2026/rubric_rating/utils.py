from functools import partial
import numpy as np
import datasets

##DATA LOADING
def process_docs(dataset: datasets.Dataset) -> datasets.Dataset:
    def _process_doc(doc):
        # Extract nested fields and flatten them for easy templating
        return {
            "context": doc["input"]["context"],
            "question": doc["input"]["question"],
            "answer": doc["input"]["answer"],
            "rubric_fc": doc["input"]["rubrics"].get("FC", ""),
            "rubric_pc": doc["input"]["rubrics"].get("PC", ""),
            "rubric_nc": doc["input"]["rubrics"].get("NC", ""),
            # Ensure the label is an integer so it maps correctly to the index of our choices
            "label": int(doc["label"])
        }

    return dataset.map(_process_doc)


def process_docs_yesno(dataset: datasets.Dataset) -> datasets.Dataset:
    def _process_doc(doc, checked_label):
        # Extract nested fields and flatten them for easy templating
        return {
            "context": doc["input"]["context"],
            "question": doc["input"]["question"],
            "answer": doc["input"]["answer"],
            "rubric_fc": doc["input"]["rubrics"].get("FC", ""),
            "rubric_pc": doc["input"]["rubrics"].get("PC", ""),
            "rubric_nc": doc["input"]["rubrics"].get("NC", ""),
            # Ensure the label is an integer so it maps correctly to the index of our choices
            "checked_label": int(checked_label),
            "label": int(1 if doc["label"] == checked_label else 0)
        }

    return datasets.concatenate_datasets([dataset.map(partial(_process_doc, checked_label=0)),
                                          dataset.map(partial(_process_doc, checked_label=1)),
                                          dataset.map(partial(_process_doc, checked_label=2))])


def process_docs_lang_domain(dataset, lang, domain):
    return process_docs(dataset.filter(lambda x: x["lang"] == lang and x["fileid"].split("/")[1] == domain))

def process_docs_lang_domain_yesno(dataset, lang, domain):
    return process_docs_yesno(dataset.filter(lambda x: x["lang"] == lang and x["fileid"].split("/")[1] == domain))

pairs = [["cs", "counseling"], ["cs", "demagog"], ["cs", "popular_science"], ["da", "counseling"], ["da", "demagog"], ["da", "popular_science"], ["de", "counseling"], ["de", "demagog"], ["de", "popular_science"], ["el", "counseling"], ["el", "demagog"], ["el", "popular_science"], ["en", "counseling"], ["en", "demagog"], ["en", "popular_science"], ["fi", "counseling"], ["fi", "demagog"], ["fi", "popular_science"], ["ga", "counseling"], ["ga", "demagog"], ["ga", "popular_science"], ["hu", "counseling"], ["hu", "demagog"], ["hu", "popular_science"], ["pt", "counseling"], ["pt", "demagog"], ["pt", "popular_science"], ["ro", "counseling"], ["ro", "demagog"], ["ro", "popular_science"], ["sr", "counseling"], ["sr", "demagog"], ["sr", "popular_science"], ["sv", "counseling"], ["sv", "demagog"], ["sv", "popular_science"], ["uk", "counseling"], ["uk", "demagog"], ["uk", "popular_science"]]

for lang, domain in pairs:
    exec(f"""process_rubric_rating_{domain}_{lang} = partial(process_docs_lang_domain, lang=lang, domain=domain)""")
    exec(f"""process_rubric_rating_yesno_{domain}_{lang} = partial(process_docs_lang_domain_yesno, lang=lang, domain=domain)""")

def load_to_tuple(doc):
    splits = "Examples:\n"
    context = doc["context"]
    question = doc["question"]
    answer = doc["answer"]
    rubric_nc = doc["rubric_nc"].split(splits)[0]
    rubric_pc = doc["rubric_pc"].split(splits)[0]
    rubric_fc = doc["rubric_fc"].split(splits)[0]
    return (context, question, answer, rubric_nc, rubric_pc, rubric_fc)


##DATA MANAGEMENT
def doc_to_text_hybrid(doc) -> str:
    context, question, answer, rubric_nc, rubric_pc, rubric_fc = load_to_tuple(doc)

    # Construct the prompt using full words for the credit levels
    prompt = (
        "You are an expert grader evaluating a student's answer based on a specific rubric.\n\n"
        f"Context:\n{context}\n\n"
        f"Question:\n{question}\n\n"
        f"Student Answer:\n{answer}\n\n"
        "Rubric:\n"
        f"0 (No Credit):\n{rubric_nc}\n\n"
        f"1 (Partial Credit):\n{rubric_pc}\n\n"
        f"2 (Full Credit):\n{rubric_fc}\n\n"
        "Based on the rubric, assign the appropriate score (0, 1, or 2) to the student's answer.\nScore:"
    )
    return prompt

def doc_to_text_long(doc) -> str:
    context, question, answer, rubric_nc, rubric_pc, rubric_fc = load_to_tuple(doc)

    # Construct the prompt using full words for the credit levels
    prompt = (
        "You are an expert grader evaluating a student's answer based on a specific rubric.\n\n"
        f"Context:\n{context}\n\n"
        f"Question:\n{question}\n\n"
        f"Student Answer:\n{answer}\n\n"
        "Rubric:\n"
        f"No Credit:\n{rubric_nc}\n\n"
        f"Partial Credit:\n{rubric_pc}\n\n"
        f"Full Credit:\n{rubric_fc}\n\n"
        "Based on the rubric, assign the appropriate score (0, 1, or 2) to the student's answer.\nScore:"
    )
    return prompt

def doc_to_text_numbers(doc) -> str:
    context, question, answer, rubric_nc, rubric_pc, rubric_fc = load_to_tuple(doc)

    # Construct the prompt using numbers for the credit levels
    prompt = (
        "You are an expert grader evaluating a student's answer based on a specific rubric.\n\n"
        f"Context:\n{context}\n\n"
        f"Question:\n{question}\n\n"
        f"Student Answer:\n{answer}\n\n"
        "Rubric:\n"
        f"0:\n{rubric_nc}\n\n"
        f"1:\n{rubric_pc}\n\n"
        f"2:\n{rubric_fc}\n\n"
        "Based on the rubric, assign the appropriate score (0, 1, or 2) to the student's answer.\nScore:"
    )
    return prompt

def doc_to_text_yesno(doc) -> str:
    context, question, answer, rubric_nc, rubric_pc, rubric_fc = load_to_tuple(doc)

    # Construct the prompt using numbers for the credit levels
    prompt = (
        "You are an expert grader evaluating a student's answer based on a specific rubric.\n\n"
        f"Context:\n{context}\n\n"
        f"Question:\n{question}\n\n"
        f"Student Answer:\n{answer}\n\n"
        "Rubric:\n"
        f"0:\n{rubric_nc}\n\n"
        f"1:\n{rubric_pc}\n\n"
        f"2:\n{rubric_fc}\n\n"
        f"Based on the rubric, can the student's answer be rated as {doc['checked_label']}?\\Verdict (Yes/No):"
    )
    return prompt

def list_fewshot_samples() -> list[dict]:
    return [
        # Example 1: No Credit (Score: 0)
        {
            "context": "Photosynthesis is the process by which green plants use sunlight, water, and carbon dioxide to create oxygen and energy in the form of sugar.",
            "question": "What three specific inputs do plants need for photosynthesis?",
            "answer": "Plants need soil, nutrients, and fertilizer to grow tall.",
            "rubric_nc": "Fails to mention any of the three required inputs (sunlight, water, carbon dioxide).",
            "rubric_pc": "Mentions 1 or 2 of the correct inputs.",
            "rubric_fc": "Correctly identifies all three: sunlight, water, and carbon dioxide.",
            "label": 0
        },

        # Example 2: Partial Credit (Score: 1)
        {
            "context": "The Apollo 11 mission landed on the Moon on July 20, 1969. The historic crew consisted of Neil Armstrong, Buzz Aldrin, and Michael Collins.",
            "question": "Who were the astronauts on the Apollo 11 mission, and what year did they land?",
            "answer": "The mission happened in 1969 and the astronauts were Neil Armstrong and Buzz Aldrin.",
            "rubric_nc": "Provides an incorrect year and incorrect/missing names.",
            "rubric_pc": "Provides the correct year but misses at least one astronaut, OR names all three astronauts but misses/gets the year wrong.",
            "rubric_fc": "Correctly names all three astronauts (Armstrong, Aldrin, Collins) AND the year 1969.",
            "label": 1
        },

        # Example 3: Full Credit (Score: 2)
        {
            "context": "Under standard atmospheric pressure, water freezes at 0°C (32°F) and boils at 100°C (212°F).",
            "question": "At what temperatures does water freeze and boil in Celsius?",
            "answer": "Water freezes at 0 degrees Celsius and boils at 100 degrees Celsius.",
            "rubric_nc": "Provides incorrect temperatures for both, or answers in Fahrenheit.",
            "rubric_pc": "Correctly states either the freezing point or the boiling point in Celsius, but not both.",
            "rubric_fc": "Accurately states both 0°C for freezing and 100°C for boiling.",
            "label": 2
        }
    ]

def list_fewshot_samples_yesno() -> list[dict]:
    data = list_fewshot_samples()
    yesno_samples = []
    for sample in data:
        for checked_label in [0, 1, 2]:
            yesno_sample = sample.copy()
            yesno_sample["checked_label"] = checked_label
            yesno_sample["label"] = 1 if sample["label"] == checked_label else 0
            yesno_samples.append(yesno_sample)
    return yesno_samples


def process_results(doc, results):
    # Extract log-likelihoods for choices [0, 1, 2] and get predicted class
    lls = [res[0] for res in results]
    pred = int(np.argmax(lls))
    pred_second = int(np.argsort(lls)[-2])  # Get the second highest log-likelihood index
    gold = int(doc["label"])

    # Standard 3-class accuracy
    r3_1 = float(pred == gold)

    # Recall@2: True if either the top or second choice is correct
    r3_2 = float(pred == gold or pred_second == gold)

    # Collapsed 0+1 vs 2: True if both are 2, or both are in {0, 1}
    acc_01_vs_2 = float((pred == 2) == (gold == 2))

    # Collapsed 0 vs 1+2: True if both are 0, or both are in {1, 2}
    acc_0_vs_12 = float((pred == 0) == (gold == 0))

    return {
        "r@1": r3_1,
        "r@2": r3_2,
        "acc_01_vs_2": acc_01_vs_2,
        "acc_0_vs_12": acc_0_vs_12,
    }