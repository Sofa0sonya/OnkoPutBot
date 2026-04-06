import json
import os
import re
from collections import Counter

import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter


DEFAULT_PDF_DIRECTORY = "C:\\Users\\admin\\Desktop\\dir\\onco"
DEFAULT_ONCODOC_PATH = "C:\\Users\\admin\\Desktop\\dir\\oncodoc.json"
OUTPUT_CHUNKS_FILE = "medical_chunks_final.json"
OUTPUT_ONCODOC_FILE = "oncodoc_processed.json"


class MedicalPDFProcessor:
    """Быстрый и устойчивый процессор PDF для медицинских документов."""

    def __init__(self, chunk_size=1100, chunk_overlap=180, min_chunk_length=80):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_length = min_chunk_length
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", "; ", ": ", " ", ""],
        )

    @staticmethod
    def normalize_text(text):
        if not text:
            return ""
        text = text.replace("\x00", " ")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"[‐‑–—]", "-", text)
        text = re.sub(r"(?<=\w)-\s+\n\s*(?=\w)", "", text)
        text = re.sub(r"\s+([,.;:%)])", r"\1", text)
        text = re.sub(r"([(])\s+", r"\1", text)
        return text.strip()

    @staticmethod
    def remove_repeated_lines(page_texts, min_repeat_pages=3):
        line_counter = Counter()
        page_lines = []

        for text in page_texts:
            lines = [re.sub(r"\s+", " ", line.strip()) for line in text.splitlines() if line.strip()]
            page_lines.append(lines)
            line_counter.update(set(lines))

        repeated = {
            line
            for line, count in line_counter.items()
            if count >= min_repeat_pages and len(line) <= 120
        }

        cleaned_pages = []
        for lines in page_lines:
            filtered = [line for line in lines if line not in repeated]
            cleaned_pages.append("\n".join(filtered))
        return cleaned_pages

    @staticmethod
    def detect_cancer_name(filename):
        stem = os.path.splitext(filename)[0]
        stem = stem.replace("_", " ").replace("-", " ")
        stem = re.sub(r"\s+", " ", stem).strip()
        return stem.title()

    def extract_pdf_text(self, pdf_path):
        page_texts = []
        with pdfplumber.open(pdf_path) as pdf:
            for page_idx, page in enumerate(pdf.pages, start=1):
                text = page.extract_text(x_tolerance=2, y_tolerance=3) or ""
                text = self.normalize_text(text)
                if text:
                    page_texts.append(f"Страница {page_idx}:\n{text}")
        return page_texts

    def build_chunks(self, page_texts, filename, cancer_name):
        cleaned_pages = self.remove_repeated_lines(page_texts)
        full_text = "\n\n".join(page for page in cleaned_pages if page.strip())
        full_text = self.normalize_text(full_text)

        if not full_text:
            return []

        raw_chunks = self.text_splitter.split_text(full_text)
        chunks = []
        total_chunks = 0

        for raw_idx, chunk in enumerate(raw_chunks):
            chunk = self.normalize_text(chunk)
            if len(chunk) < self.min_chunk_length:
                continue

            pages = sorted({int(m.group(1)) for m in re.finditer(r"Страница (\d+)", chunk)})
            chunks.append(
                {
                    "text": chunk,
                    "cancer_type": cancer_name,
                    "chunk_id": f"{cancer_name.replace(' ', '_')}_{total_chunks}",
                    "metadata": {
                        "source_file": filename,
                        "chunk_number": total_chunks,
                        "source_pages": pages,
                        "text_length": len(chunk),
                        "has_tables_like_content": bool(re.search(r"\bтабл\.|\|", chunk.lower())),
                    },
                }
            )
            total_chunks += 1

        for chunk in chunks:
            chunk["metadata"]["total_chunks_file"] = total_chunks
        return chunks


def process_pdfs_smart(pdf_directory):
    """Ускоренная обработка PDF с очисткой повторяющихся колонтитулов."""
    processor = MedicalPDFProcessor()
    all_chunks = []
    processed_files = 0

    if not os.path.isdir(pdf_directory):
        raise FileNotFoundError(f"Каталог не найден: {pdf_directory}")

    for filename in sorted(os.listdir(pdf_directory)):
        if not filename.lower().endswith(".pdf"):
            continue

        pdf_path = os.path.join(pdf_directory, filename)
        cancer_name = processor.detect_cancer_name(filename)
        print(f"📄 Обрабатывается: {filename} -> {cancer_name}")

        try:
            page_texts = processor.extract_pdf_text(pdf_path)
            if not page_texts:
                print(f"⚠️ Пустой файл: {filename}")
                continue

            chunks = processor.build_chunks(page_texts, filename, cancer_name)
            all_chunks.extend(chunks)
            processed_files += 1
            print(f"✅ Создано {len(chunks)} чанков")
        except Exception as exc:
            print(f"❌ Ошибка обработки {filename}: {exc}")

    return all_chunks, processed_files


def load_oncodoc_data(oncodoc_path):
    """Загружаем данные о диагностике из oncodoc.json."""
    if not os.path.exists(oncodoc_path):
        print(f"⚠️ Файл диагностики не найден: {oncodoc_path}")
        return []

    try:
        with open(oncodoc_path, "r", encoding="utf-8") as f:
            oncodoc_data = json.load(f)
        print(f"✅ Загружены данные о {len(oncodoc_data)} диагностических процедурах")
        return oncodoc_data
    except Exception as exc:
        print(f"❌ Ошибка загрузки oncodoc.json: {exc}")
        return []


def main_process_pdfs():
    """Основная функция обработки PDF."""
    pdf_directory = os.environ.get("MEDICAL_PDF_DIRECTORY", DEFAULT_PDF_DIRECTORY)
    oncodoc_path = os.environ.get("MEDICAL_ONCODOC_PATH", DEFAULT_ONCODOC_PATH)

    print("🚀 Начинаем обработку медицинских PDF...")
    chunks, processed_files = process_pdfs_smart(pdf_directory)
    oncodoc_data = load_oncodoc_data(oncodoc_path)

    with open(OUTPUT_CHUNKS_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    if oncodoc_data:
        with open(OUTPUT_ONCODOC_FILE, "w", encoding="utf-8") as f:
            json.dump(oncodoc_data, f, ensure_ascii=False, indent=2)

    print("\n🎉 ОБРАБОТКА ЗАВЕРШЕНА!")
    print("📊 Статистика:")
    print(f"   • Обработано файлов: {processed_files}")
    print(f"   • Создано чанков: {len(chunks)}")
    print(f"   • Сохранено в: {OUTPUT_CHUNKS_FILE}")

    cancer_types = sorted({chunk["cancer_type"] for chunk in chunks})
    print(f"\n📋 Обработанные виды рака ({len(cancer_types)}):")
    for i, cancer_type in enumerate(cancer_types, 1):
        chunks_count = sum(1 for chunk in chunks if chunk["cancer_type"] == cancer_type)
        print(f"   {i:2d}. {cancer_type}: {chunks_count} чанков")

    return chunks


if __name__ == "__main__":
    main_process_pdfs()
