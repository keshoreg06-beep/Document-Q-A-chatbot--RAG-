"""
This module is responsible for parsing PDF documents and extracting text content.
"""

import pdfplumber

def extract_text_from_pdf(uploaded_file) -> str:
    """
    Accept a Streamlit UploadedFile object, extract and clean text from PDF.
    """
    try:
        all_text = []
        with pdfplumber.open(uploaded_file) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    all_text.append(text)
        
        # Join with newline
        raw_text = "\n".join(all_text)
        
        # Clean text
        cleaned_lines = []
        for line in raw_text.split("\n"):
            stripped_line = line.strip()
            # Remove empty or very short lines (headers/footers)
            if len(stripped_line) >= 3:
                cleaned_lines.append(stripped_line)
        
        return "\n".join(cleaned_lines)
        
    except Exception as e:
        print(f"Error extracting text from PDF: {e}")
        return ""

def get_pdf_metadata(uploaded_file) -> dict:
    """
    Extract basic metadata from the PDF file.
    """
    try:
        with pdfplumber.open(uploaded_file) as pdf:
            num_pages = len(pdf.pages)
            return {
                "num_pages": num_pages,
                "filename": uploaded_file.name
            }
    except Exception as e:
        print(f"Error extracting PDF metadata: {e}")
        return {"num_pages": 0, "filename": "unknown"}
