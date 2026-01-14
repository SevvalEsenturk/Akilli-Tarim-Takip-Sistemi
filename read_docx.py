import sys

try:
    from docx import Document
except ImportError:
    print("python-docx kütüphanesi yüklü değil. Yükleniyor...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "python-docx"])
    from docx import Document

def read_docx(file_path):
    """Word dosyasını okur ve içeriğini döndürür"""
    try:
        doc = Document(file_path)
        full_text = []

        print(f"\n{'='*80}")
        print(f"DOSYA: {file_path}")
        print(f"{'='*80}\n")

        for para in doc.paragraphs:
            if para.text.strip():
                full_text.append(para.text)
                print(para.text)

        # Tabloları da okuma
        if doc.tables:
            print("\n--- TABLOLAR ---\n")
            for i, table in enumerate(doc.tables):
                print(f"\nTablo {i+1}:")
                for row in table.rows:
                    row_data = [cell.text for cell in row.cells]
                    print(" | ".join(row_data))

        return '\n'.join(full_text)
    except Exception as e:
        print(f"Hata: {e}")
        return None

if __name__ == "__main__":
    # Her iki dosyayı da oku
    files = [
        "Akıllı Tarımda Yapay Zekâ Destekli Optimizasyon ve Kullanıcı Arayüzü Geliştirme_.docx",
        "YILMAZAR_20291270.docx"
    ]

    for file in files:
        read_docx(file)
        print("\n" + "="*80 + "\n")
