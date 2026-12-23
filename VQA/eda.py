from pathlib import Path
import json
import matplotlib.pyplot as plt
from collections import Counter

base = Path("/home/elgin-dev/project/VAQ/dataset/CLEVR_sample_500_fixed")

# ---------- IMAGE ANALYSIS ----------

print("\n========== IMAGE ANALYSIS ==========")

img_ext = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tiff"}

things = ["test", "train", "val"]

for split in things:
    folder = base / "images" / split

    if folder.is_dir():
        total = sum(
            1 for i in folder.iterdir()
            if i.suffix.lower() in img_ext
            and (i.is_file() or i.is_symlink())
        )

        print(f"{split}_images: {total}")

    else:
        print(f"{split}: Directory not found")
#__plt view
img_folder = base / "images" / "train"

# Get sample image
images = sorted(img_folder.glob("*.png"))

if images:
    img_path = images[0]
    img = plt.imread(img_path)
    plt.imshow(img)
    plt.title(img_path.name)
    plt.axis("off")
    plt.show(block=False)
    plt.pause(4)
    plt.close()


# ---------- QUESTION ANALYSIS ----------

print("\n========== QUESTION ANALYSIS ==========")

question_base = base / "questions"

for split in ["train", "val", "test"]:

    que_path = question_base / f"CLEVR_{split}_questions.json"

    if que_path.exists():

        with open(que_path, "r") as file:
            data = json.load(file)

        print(f"\n--- {split.upper()} QUESTIONS ---")

        print("JSON keys:", list(data.keys()))

        questions = data.get("questions", [])

        print("Total questions:", len(questions))

        if questions:
            print("\nSample question:")
            print("Question:", questions[0].get("question"))
            print("Answer:", questions[0].get("answer"))
            print("Image:", questions[0].get("image_filename"))
        
        answers = [
        str(q["answer"])
        for q in questions
        if "answer" in q and q["answer"] is not None
    ]

    if not answers:
        print(f"{split}: No answers available")
        continue

  
    answer_counts = Counter(answers)

    print(f"\n{split.upper()} ANSWER DISTRIBUTION")
    print("Total answers:", len(answers))
    print("Unique answers:", len(answer_counts))

    for answer, count in answer_counts.most_common(10):
        print(f"{answer}: {count}")

    top_answers = answer_counts.most_common(10)

    labels = [answer for answer, count in top_answers]
    values = [count for answer, count in top_answers]

    plt.figure(figsize=(10, 5))
    plt.bar(labels, values)

    plt.xlabel("Answers")
    plt.ylabel("Frequency")
    plt.title(f"{split.upper()} - Top 10 Answer Distribution")

    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

else:
        print(f"{split}: Questions file not found")
