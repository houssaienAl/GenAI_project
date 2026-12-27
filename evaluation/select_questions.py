"""How data/triviaqa.json was made. No need to run it again.

    pip install pyarrow
    python -m evaluation.select_questions validation-00000-of-00001.parquet

The parquet file comes from Hugging Face, dataset mandarjoshi/trivia_qa, folder
rc.nocontext, at the revision below. Questions are drawn at random with a fixed
seed, so nobody chose the ones that suit us.
"""

import json
import random
import sys

from evaluation.dataset import DATA_FILE

REVISION = "0f7faf33a3908546c6fd5b73a660e0f8ff173c2f"
SEED = 0
SIZES = {"evaluation": 50, "calibration": 100}


def main(parquet_file: str) -> None:
    import pyarrow.parquet

    table = pyarrow.parquet.read_table(
        parquet_file, columns=["question_id", "question", "answer"]
    )
    unique = {}  # the same question can be there twice, from the web and from Wikipedia
    for row in table.to_pylist():
        unique.setdefault(row["question"].strip(), row)
    drawn = iter(random.Random(SEED).sample(sorted(unique), sum(SIZES.values())))

    data = {
        "source": "mandarjoshi/trivia_qa, rc.nocontext, validation",
        "revision": REVISION,
        "seed": SEED,
    }
    for name, size in SIZES.items():
        data[name] = []
        for _ in range(size):
            question = next(drawn)
            answer = unique[question]["answer"]
            data[name].append(
                {
                    "id": unique[question]["question_id"],
                    "question": question,
                    "answer": answer["value"],
                    "aliases": answer["aliases"],
                }
            )
    DATA_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
