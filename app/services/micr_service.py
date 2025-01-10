import numpy as np
import cv2
from io import BytesIO
from PIL import Image
import requests
from app.config import Settings
from app.utils.model_utils import processor, model, tokenizer

settings = Settings()

async def extract_micr_url(image_url: str):
    """
    Extract MICR text from an image URL.
    """
    # Download the image
    response = requests.get(image_url, stream=True)
    response.raise_for_status()
    image = Image.open(BytesIO(response.content)).convert("RGB")

    # Get image dimensions
    width, height = image.size

    # Calculate the cropping area for the bottom 30%
    top = height * 0.8  # Adjust this to 0.8 if needed
    bottom = height
    left = 0
    right = width

    # Crop the image
    cropped_image = image.crop((left, top, right, bottom))

    # Process the cropped image
    pixel_values = processor(cropped_image, return_tensors="pt").pixel_values
    outputs = model.generate(pixel_values)
    predicted_text = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]

    return {"micr_line": predicted_text}
