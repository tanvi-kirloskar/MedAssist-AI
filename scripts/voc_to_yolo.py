import os
import xml.etree.ElementTree as ET

# Classes
classes = ["RBC", "WBC", "Platelets"]

# Change these paths to your dataset location
xml_dir = r"C:\Tanvi\Projects\YOLO-Project\BCCD-dataset\archive\BCCD_Dataset-master\BCCD\Annotations"

output_dir = r"C:\Tanvi\Projects\YOLO-Project\BCCD-dataset\archive\BCCD_Dataset-master\BCCD\labels"

os.makedirs(output_dir, exist_ok=True)


def convert(size, box):
    dw = 1.0 / size[0]
    dh = 1.0 / size[1]

    x = (box[0] + box[1]) / 2.0
    y = (box[2] + box[3]) / 2.0

    w = box[1] - box[0]
    h = box[3] - box[2]

    x *= dw
    w *= dw

    y *= dh
    h *= dh

    return (x, y, w, h)


for xml_file in os.listdir(xml_dir):

    if not xml_file.endswith(".xml"):
        continue

    xml_path = os.path.join(xml_dir, xml_file)

    tree = ET.parse(xml_path)
    root = tree.getroot()

    size = root.find("size")

    w = int(size.find("width").text)
    h = int(size.find("height").text)

    output_file = os.path.join(
        output_dir,
        xml_file.replace(".xml", ".txt")
    )

    with open(output_file, "w") as out_file:

        for obj in root.iter("object"):

            cls = obj.find("name").text

            if cls not in classes:
                continue

            cls_id = classes.index(cls)

            xmlbox = obj.find("bndbox")

            b = (
                float(xmlbox.find("xmin").text),
                float(xmlbox.find("xmax").text),
                float(xmlbox.find("ymin").text),
                float(xmlbox.find("ymax").text),
            )

            bb = convert((w, h), b)

            out_file.write(
                str(cls_id)
                + " "
                + " ".join([str(round(a, 6)) for a in bb])
                + "\n"
            )

print("Conversion Complete!")