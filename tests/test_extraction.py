import io
import urllib.error

import pytest
from PIL import Image
from reportlab.pdfgen import canvas

from heart_risk import extraction
from heart_risk.extraction import FIELD_SPEC, extract_image, extract_pdf, validate_extraction
from heart_risk.ollama_client import OllamaClient, OllamaTimeout, OllamaUnavailable


def extraction_payload():
    return {
        field: {"value": None, "unit": None, "confidence": None}
        for field in FIELD_SPEC
    }


def jpeg_bytes(width=100, height=80):
    output = io.BytesIO()
    Image.new("RGB", (width, height), "white").save(output, format="JPEG")
    return output.getvalue()


def pdf_bytes_with_pages(page_count=2):
    output = io.BytesIO()
    pdf = canvas.Canvas(output)
    for number in range(page_count):
        pdf.drawString(40, 750, f"Report page {number + 1}")
        pdf.showPage()
    pdf.save()
    return output.getvalue()


def test_schema_validation_unit_conversion_and_impossible_values():
    payload = extraction_payload()
    payload["total_cholesterol"] = {
        "value": 5,
        "unit": "mmol/L",
        "confidence": 0.9,
    }
    payload["fasting_glucose"] = {
        "value": 5,
        "unit": "mmol/L",
        "confidence": 0.9,
    }
    payload["age"] = {"value": 130, "unit": "years", "confidence": 0.4}

    result = validate_extraction(payload)
    assert result.values["total_cholesterol"] == pytest.approx(193.35)
    assert result.units["total_cholesterol"] == "mg/dL"
    assert result.values["fasting_glucose"] == pytest.approx(90.09)
    assert result.values["age"] is None
    assert "out of expected range" in result.field_flags["age"][0]
    assert "low extraction confidence" in result.field_flags["age"][1]


def test_schema_rejects_missing_fields_bad_units_and_non_json():
    with pytest.raises(ValueError, match="valid JSON"):
        validate_extraction("not json")
    with pytest.raises(ValueError, match="fixed field schema"):
        validate_extraction({})

    payload = extraction_payload()
    payload["hdl"] = {"value": 50, "unit": "cm", "confidence": 0.9}
    with pytest.raises(ValueError, match="unsupported unit"):
        validate_extraction(payload)


def test_image_is_downscaled_and_ollama_offline_uses_local_fallback(monkeypatch):
    resized = extraction._encode_image(jpeg_bytes(2400, 1000))
    with Image.open(io.BytesIO(resized)) as image:
        assert max(image.size) <= 1600

    class OfflineClient:
        def chat(self, prompt, **kwargs):
            del prompt, kwargs
            raise OllamaUnavailable("offline")

    monkeypatch.setattr(
        extraction,
        "_ocr_text",
        lambda _: "Age: 55 years Blood Pressure: 120/80 mmHg",
    )
    result = extract_image(jpeg_bytes(), OfflineClient())
    assert result.source == "tesseract-ocr"
    assert result.values["age"] == 55
    assert result.values["systolic_bp"] == 120


def test_local_ollama_unavailable_has_explicit_message(monkeypatch):
    client = OllamaClient(host="http://localhost", timeout=1, num_ctx=4096)

    def refused(request, timeout=None):
        del request, timeout
        raise urllib.error.URLError(ConnectionRefusedError())

    monkeypatch.setattr("urllib.request.urlopen", refused)
    with pytest.raises(OllamaUnavailable, match="AI assistant offline"):
        client.chat("test")


def test_local_ollama_timeout_has_explicit_message(monkeypatch):
    client = OllamaClient(host="http://localhost", timeout=1, num_ctx=4096)

    def timed_out(request, timeout=None):
        del request, timeout
        raise urllib.error.URLError(TimeoutError())

    monkeypatch.setattr("urllib.request.urlopen", timed_out)
    with pytest.raises(OllamaTimeout, match="request timed out"):
        client.chat("test")


def test_pdf_processes_each_page_as_a_separate_model_request():
    class PageClient:
        def __init__(self):
            self.images = []

        def chat(self, prompt, *, image, response_schema, temperature):
            del prompt, response_schema, temperature
            self.images.append(image)
            return extraction.json.dumps(extraction_payload())

    client = PageClient()
    result = extract_pdf(pdf_bytes_with_pages(), client)
    assert len(client.images) == 2
    assert result.source == "pdf-pages"
    assert all(len(image) < 200_000 for image in client.images)


def test_pdfplumber_text_fallback_works_when_ollama_is_offline():
    output = io.BytesIO()
    pdf = canvas.Canvas(output)
    pdf.drawString(40, 750, "Age: 55 years Blood Pressure: 120/80 mmHg")
    pdf.save()

    class OfflineClient:
        def chat(self, prompt, **kwargs):
            del prompt, kwargs
            raise OllamaUnavailable("offline")

    result = extract_pdf(output.getvalue(), OfflineClient())
    assert result.values["age"] == 55
    assert result.values["diastolic_bp"] == 80
