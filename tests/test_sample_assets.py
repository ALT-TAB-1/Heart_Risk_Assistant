from pathlib import Path

from PIL import Image

from heart_risk.extraction import extract_pdf
from heart_risk.ollama_client import OllamaUnavailable


SAMPLES = Path(__file__).resolve().parents[1] / "samples"


def test_synthetic_sample_reports_are_valid_and_parseable():
    pdf_path = SAMPLES / "sample_report.pdf"
    image_path = SAMPLES / "sample_report.png"
    assert pdf_path.is_file()
    assert image_path.is_file()
    with Image.open(image_path) as image:
        image.verify()

    class OfflineClient:
        def chat(self, prompt, **kwargs):
            del prompt, kwargs
            raise OllamaUnavailable("offline")

    result = extract_pdf(pdf_path.read_bytes(), OfflineClient())
    assert result.values["age"] == 45
    assert result.values["systolic_bp"] == 124
    assert result.values["total_cholesterol"] == 190
