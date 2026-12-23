from pathlib import Path
import json
import matplotlib.pyplot as plt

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

    # Read image
    img = plt.imread(img_path)

    # Display image
    plt.imshow(img)
    plt.title(img_path.name)
    plt.axis("off")

    # Display for 4 seconds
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

    else:
        print(f"{split}: Questions file not found")