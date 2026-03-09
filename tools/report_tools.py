from langchain_core.tools import tool
import docx
from docx.shared import Pt
import os

@tool("generate_word_document_tool")
def generate_word_document_tool(ticker: str, report_content: str) -> str:
    """
    Generates a formal Word document (.docx) containing the investment memo.
    Returns the file path of the saved document.
    """
    try:
        # Create output directory if it doesn't exist
        os.makedirs("output_reports", exist_ok=True)
        filename = f"output_reports/{ticker}_Investment_Memo.docx"
        
        doc = docx.Document()
        doc.add_heading(f'AlphaOS Investment Memo: {ticker}', 0)
        
        # Add basic formatting parsing
        paragraphs = report_content.split('\n\n')
        for para in paragraphs:
            if para.startswith('#') or para.startswith('SECTION'):
                doc.add_heading(para.replace('#', '').strip(), 1)
            else:
                p = doc.add_paragraph(para.strip())
                
        doc.save(filename)
        return f"Document successfully generated and saved to: {filename}"
        
    except Exception as e:
        return f"Failed to generate Word document: {str(e)}"
