from pydantic import BaseModel, HttpUrl


class MICRDetails(BaseModel):
    cheque_number: str
    bank_code: str
    branch_code: str
    account_number: str
    document_type: str
    currency_code: str


class ProcessChequeGPTRequest(BaseModel):
    image_url: HttpUrl

class ImageURLRequest(BaseModel):
    image_url: str

