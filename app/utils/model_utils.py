from transformers import AutoProcessor, VisionEncoderDecoderModel, AutoTokenizer


# Load the model and tokenizer
model_name = "harisali9211/trocr-large-printed-e13b_tesseract_MICR_ocr"
parent_model = "microsoft/trocr-large-printed"

processor = AutoProcessor.from_pretrained(model_name)
model = VisionEncoderDecoderModel.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(parent_model)