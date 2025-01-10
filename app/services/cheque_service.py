import os
import time

import aiofiles
import ollama
import requests
from fastapi import UploadFile, HTTPException

from app.config import settings


async def process_cheque_gpt(image_url):
    payload = {
        "model": settings.GPT_MODEL,
        "messages": [
            {
                "role": "system",
                "content": settings.GPT_SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": settings.GPT_USER_PROMPT,
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"{image_url}"
                        }
                    }
                ]
            }
        ],
        "temperature": int(settings.GPT_TEMPERATURE),
    }

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {settings.GPT_API_KEY}",
    }
    gpt_response = requests.post(
        "https://api.openai.com/v1/chat/completions",
        json=payload,
        headers=headers
    )

    if gpt_response.status_code != 200:
        raise Exception(f"GPT API error: {gpt_response.text}")

    gpt_data = gpt_response.json()
    choices = gpt_data.get("choices", [])
    if not choices:
        raise HTTPException(
            status_code=500,
            detail="No response from GPT API or invalid response structure."
        )

    assistant_message = choices[0]["message"]["content"]

    extracted_details = eval(assistant_message.strip("```json").strip())

    return extracted_details

async def process_cheque_lama(file: UploadFile):
    temp_file_path = f"/tmp/{file.filename}"
    async with aiofiles.open(temp_file_path, 'wb') as out_file:
        content = await file.read()
        await out_file.write(content)

    prompt = """
        You are a highly specialized language model designed to extract precise and deterministic information from Pakistani cheque images with accuracy and validation. Your objective is to extract specific fields and ensure their correctness. 
        The fields include:
        - **Cheque Number**: Labeled as 'Cheque No,' typically located in the top-right section of the cheque, just above the date field. It consists of 6–10 characters, numeric or alphanumeric, sometimes including spaces.
        - **Date**: Positioned below the cheque number in dd/mm/yyyy format. Validate its plausibility to ensure it matches this format.
        - **Bank Name**: Prominently printed near the top left of the cheque and must match a predefined list. 
        - **Bank Code**: A 3-digit numeric identifier corresponding to the Bank Name:
          - 001: STATE BANK OF PAKISTAN, 002: STATE BANK N.NAZIMABAD, 010: ZARAI TARAQIATI BANK LIMITED, ...
          (include the rest of your list here)
        - **IBAN**: Positioned below the 'Rupees (in words)' section, starting with 'PK' followed by 24 alphanumeric characters. Validate its structure and checksum.
        - **Account Holder Name**: Computer-printed, below the IBAN number.
        - **Payee Name**: Found in the "Pay" section followed by a handwritten name, positioned between the branch address and 'Rupees (in words)' section.
        - **Amount Written**: In the 'Rupees' section, handwritten between the Payee Name and IBAN section.
        - **Amount Numeric**: Between the date at the top and signature at the bottom, in a distinct box prefixed by 'PKR'. Ensure only numeric characters.
        - **Signatures**:
          - **Signature Presence**: 'TRUE' if one or more signatures detected, 'FALSE' otherwise.
          - **Signature Count**: Number of distinct signatures detected. Set to 0 if none.
        - **Stamps**:
          - **Stamp Presence**: 'TRUE' if one or more circular stamps detected near the signature area.
          - **Stamp Count**: Number of distinct circular stamps detected. Set to 0 if none.

        Describe the cheque in the following image:
        
        Extract and return the following details from the provided cheque image in JSON format: Cheque_Number ('Cheque No,' 6–10 characters, which may be numeric or alphanumeric, typically top-right above the date), Date (in dd-mm-yyyy format, positioned below the cheque number), Bank_Name, Bank_Code, IBAN_Number, Account_Holder_Name, Payee_Name, Amount_Written, Amount_Numeric, Signature_Presence (indicate as 'TRUE' or 'FALSE'), Signature_Count, Stamp_Presence (indicate as 'TRUE' or 'FALSE'), Stamp_Count.
        """

    userPrompt = """Extract and return the following details from the provided cheque image in JSON format: Cheque_Number ('Cheque No,' 6–10 characters, which may be numeric or alphanumeric, typically top-right above the date), Date (in dd-mm-yyyy format, positioned below the cheque number), Bank_Name, Bank_Code, IBAN_Number, Account_Holder_Name, Payee_Name, Amount_Written, Amount_Numeric, Signature_Presence (indicate as 'TRUE' or 'FALSE'), Signature_Count, Stamp_Presence (indicate as 'TRUE' or 'FALSE'), Stamp_Count."""

    start_time = time.time()

    # response = ollama.chat(model='llama3.2-vision', messages=[
    #     {
    #         'role': 'system',
    #         'content': prompt,
    #     },
    #     {
    #         'role': 'user',
    #         'content': userPrompt,
    #         "images": [temp_file_path]
    #     }
    #
    # ],
    #               )

    response = ollama.generate(model=settings.LAMA_MODEL, prompt=prompt,
                               images=[temp_file_path])

    process_time = time.time() - start_time

    os.remove(temp_file_path)

    return {
        "process_time": process_time,
        "response": response
    }
