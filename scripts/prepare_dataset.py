import os
import shutil

# ===== CHANGE THESE PATHS =====

BASE = r"C:\Tanvi\Projects\YOLO-Project\BCCD-dataset\archive\BCCD_Dataset-master\BCCD"

IMAGES = os.path.join(BASE, "JPEGImages")
LABELS = os.path.join(BASE, "labels")

TRAIN_FILE = os.path.join(BASE, "ImageSets", "Main", "train.txt")
VAL_FILE = os.path.join(BASE, "ImageSets", "Main", "val.txt")

OUTPUT = r"C:\Tanvi\Projects\YOLO-Project\MedAssist-AI\data\blood_cells"

# =============================


def copy_files(txt_file, split):

    img_out = os.path.join(OUTPUT, "images", split)
    lbl_out = os.path.join(OUTPUT, "labels", split)

    os.makedirs(img_out, exist_ok=True)
    os.makedirs(lbl_out, exist_ok=True)

    with open(txt_file, "r") as f:
        files = f.read().splitlines()

    for name in files:

        img_src = os.path.join(IMAGES, name + ".jpg")
        lbl_src = os.path.join(LABELS, name + ".txt")

        shutil.copy(img_src, img_out)
        shutil.copy(lbl_src, lbl_out)

    print(f"{split}: {len(files)} files copied")


copy_files(TRAIN_FILE, "train")
copy_files(VAL_FILE, "val")

print("Dataset prepared successfully!")