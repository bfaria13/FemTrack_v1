import pytesseract
from PIL import Image, ImageEnhance, ImageFilter
import fitz  # PyMuPDF
import os
from dotenv import load_dotenv

# Load environment variables from .env (if present)
load_dotenv()

# Optional: Set path to tesseract executable if needed
pytesseract.pytesseract.tesseract_cmd = os.environ.get("TESSERACT_EXECUTABLE_PATH")
#r'C:\Program Files\Tesseract-OCR\tesseract.exe'


class extractContent:
    def __init__(self, file_path:str, output_file:str) -> None:
        self.file_path = file_path
        self.output_file = output_file

    def extraction(self):
        if self.file_path.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tiff")):
            result = self.extract_text_from_image(self.file_path)
        elif self.file_path.lower().endswith(".pdf"):
            result = self.extract_text_from_pdf(self.file_path)
        else:
            result = "Unsupported file format."

        self.save_text_to_file(result, self.output_file)
        return result

    def preprocess_image(self, image):
        # Convert to grayscale and enhance contrast
        image = image.convert('L')
        image = image.filter(ImageFilter.SHARPEN)
        enhancer = ImageEnhance.Contrast(image)
        image = enhancer.enhance(2)
        return image

    def extract_text_from_image(self, image_path):
        image = Image.open(image_path)
        image = self.preprocess_image(image)
        text = pytesseract.image_to_string(image)
        return text

    def extract_text_from_pdf(self, pdf_path):
        doc = fitz.open(pdf_path)
        text = ""
        for page_num, page in enumerate(doc, start=1):
            pix = page.get_pixmap()
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            img = self.preprocess_image(img)
            page_text = pytesseract.image_to_string(img)
            text += f"\n--- Page {page_num} ---\n{page_text}\n"
        return text

    def save_text_to_file(self, text, output_path):
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"Text saved to {output_path}")