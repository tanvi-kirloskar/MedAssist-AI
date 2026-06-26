from utils.blood_analyzer import BloodAnalyzer

analyzer = BloodAnalyzer()

result = analyzer.analyze(
    "data/blood_cells/images/val/BloodImage_00000.jpg"
)

print(result)