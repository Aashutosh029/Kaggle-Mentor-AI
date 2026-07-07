import os
import markdown
from xhtml2pdf import pisa

class PDFExporter:
    """Exports Markdown content to a PDF file."""
    def __init__(self, output_dir="exports"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        
    def export(self, md_content: str, filename: str) -> str:
        # Convert Markdown to HTML
        html_content = markdown.markdown(md_content)
        
        # Add basic styling to make it look professional
        styled_html = f"""
        <html>
        <head>
            <style>
                body {{ font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif; padding: 40px; color: #333; }}
                h1, h2, h3 {{ color: #2c3e50; }}
                pre, code {{ background-color: #f8f9fa; padding: 5px; border-radius: 3px; font-family: monospace; }}
            </style>
        </head>
        <body>
            {html_content}
        </body>
        </html>
        """
        
        pdf_path = os.path.join(self.output_dir, filename)
        
        with open(pdf_path, "wb") as result_file:
            # convert HTML to PDF
            pisa_status = pisa.CreatePDF(styled_html, dest=result_file)
            
        if pisa_status.err:
            raise Exception("Failed to generate PDF using xhtml2pdf.")
            
        return pdf_path
