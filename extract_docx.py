from docx import Document
import sys

# Set UTF-8 encoding for output
sys.stdout.reconfigure(encoding='utf-8')

doc = Document("teaching plan - mortality projection uncertainty.docx")
full_text = []
for paragraph in doc.paragraphs:
    if paragraph.text.strip():
        full_text.append(paragraph.text)

# Save to file
with open("teaching_plan.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(full_text))

print("Text extracted and saved to teaching_plan.txt")