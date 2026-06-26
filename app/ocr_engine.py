import os
import re
import pytesseract
from PIL import Image
from PyPDF2 import PdfReader
from pdf2image import convert_from_path

class OCREngine:
    """OCR Engine using Tesseract with Bengali and English support"""
    
    def __init__(self, use_gpu=False):
        """Initialize Tesseract OCR"""
        print("Loading Tesseract OCR...")
        
        # For Windows, set the path to tesseract.exe
        # Uncomment and set your path if needed:
        # pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
        
        # Check if Bengali is available
        self.bengali_available = False
        try:
            test_img = Image.new('RGB', (50, 50), color='white')
            pytesseract.image_to_string(test_img, lang='ben')
            self.bengali_available = True
            print("Bengali language support: Available")
        except:
            print("Bengali language support: Not available")
            print("To add Bengali support:")
            print("1. Download ben.traineddata from https://github.com/tesseract-ocr/tessdata")
            print("2. Place it in the tessdata folder")
        
        print("Tesseract OCR loaded successfully")
    
    def extract_text(self, file_path):
        """Extract text from PDF or image"""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        if file_path.lower().endswith('.pdf'):
            return self._extract_from_pdf(file_path)
        elif file_path.lower().endswith(('.png', '.jpg', '.jpeg', '.tiff', '.bmp')):
            return self._extract_from_image(file_path)
        elif file_path.lower().endswith('.txt'):
            return self._extract_from_text(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_path}")
    
    def _extract_from_text(self, file_path):
        """Extract text from plain text file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
            print(f"Read text file: {len(text)} characters")
            return text
        except Exception as e:
            print(f"Error reading text file: {e}")
            return ""
    
    def _extract_from_pdf(self, pdf_path):
        """Extract text from PDF with OCR fallback"""
        print(f"Processing PDF: {os.path.basename(pdf_path)}")
        
        # Try direct text extraction first
        try:
            reader = PdfReader(pdf_path)
            direct_text = ""
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    direct_text += text + "\n"
            
            if len(direct_text.strip()) > 100:
                print(f"Direct extraction: {len(direct_text)} characters")
                return direct_text
        except Exception as e:
            print(f"Direct extraction failed: {e}")
        
        # Use OCR for scanned PDFs
        print("Converting PDF to images for OCR...")
        try:
            images = convert_from_path(pdf_path, dpi=200)
            print(f"Processing {len(images)} pages...")
            
            full_text = ""
            for i, image in enumerate(images):
                print(f"  Page {i+1}/{len(images)}")
                page_text = self._ocr_image(image)
                full_text += f"\n--- Page {i+1} ---\n{page_text}\n"
            
            return full_text
        except Exception as e:
            print(f"OCR failed: {e}")
            return ""
    
    def _extract_from_image(self, image_path):
        """Extract text from image"""
        print(f"Processing image: {os.path.basename(image_path)}")
        try:
            image = Image.open(image_path)
            return self._ocr_image(image)
        except Exception as e:
            print(f"Error opening image: {e}")
            return ""
    
    def _ocr_image(self, image):
        """OCR a single image with Bengali and English"""
        text_parts = []
        
        # Try Bengali + English combined
        if self.bengali_available:
            try:
                text = pytesseract.image_to_string(image, lang='ben+eng')
                if text and text.strip():
                    text_parts.append(text.strip())
            except:
                pass
        
        # Try English only
        try:
            text = pytesseract.image_to_string(image, lang='eng')
            if text and text.strip():
                if text.strip() not in text_parts:
                    text_parts.append(text.strip())
        except:
            pass
        
        # Try Bengali only
        if self.bengali_available:
            try:
                text = pytesseract.image_to_string(image, lang='ben')
                if text and text.strip():
                    if text.strip() not in text_parts:
                        text_parts.append(text.strip())
            except:
                pass
        
        # Try default
        if not text_parts:
            try:
                text = pytesseract.image_to_string(image)
                if text and text.strip():
                    text_parts.append(text.strip())
            except:
                pass
        
        return "\n".join(text_parts)
    
    def detect_language(self, text):
        """Detect if text is Bengali, English, or mixed"""
        if not text:
            return "unknown"
        
        bengali_pattern = re.compile(r'[\u0980-\u09FF]')
        bengali_count = len(bengali_pattern.findall(text[:1000]))
        
        english_pattern = re.compile(r'[a-zA-Z]')
        english_count = len(english_pattern.findall(text[:1000]))
        
        total = bengali_count + english_count
        if total == 0:
            return "unknown"
        
        ratio = bengali_count / total
        if ratio > 0.6:
            return "bn"
        elif ratio < 0.3:
            return "en"
        else:
            return "mixed"
    
    def get_info(self):
        """Get OCR engine information"""
        return {
            "engine": "Tesseract",
            "gpu_enabled": False,
            "languages": ["eng", "ben"] if self.bengali_available else ["eng"],
            "status": "loaded",
            "bengali_available": self.bengali_available
        }