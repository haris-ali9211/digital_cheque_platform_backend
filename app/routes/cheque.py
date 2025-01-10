from fastapi import APIRouter, UploadFile, File, HTTPException

from app.schemas.cheque import ProcessChequeGPTRequest, ImageURLRequest
from app.services.cheque_service import process_cheque_gpt, process_cheque_lama
from app.services.micr_service import extract_micr_url

router = APIRouter()


@router.post("/extract-micr/url")
async def extract_micr_url_route(request: ImageURLRequest):
    try:
        return await extract_micr_url(request.image_url)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/process-cheque-gpt/")
async def process_cheque_gpt_route(request: ProcessChequeGPTRequest):
    try:
        return await process_cheque_gpt(request.image_url)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/process-cheque-lama/")
async def process_cheque_lama_route(file: UploadFile = File(...)):
    try:
        return await process_cheque_lama(file)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
