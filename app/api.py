from fastapi import APIRouter, UploadFile, File, HTTPException
from typing import Dict, Any
from app.face_service import FaceService

router = APIRouter()


@router.post("/api/v1/verify-face")
async def verify_face(
    reference_image: UploadFile = File(...),
    selfie_image: UploadFile = File(...)
) -> Dict[str, Any]:
    """
    Endpoint to verify if two uploaded images match.

    Args:
        reference_image: The reference face image.
        selfie_image: The selfie image to compare.

    Returns:
        Dict with status, match result, similarity score, and message.
    """
    try:
        # Read image data
        ref_data = await reference_image.read()
        selfie_data = await selfie_image.read()

        # Call face service
        result = FaceService.verify_faces(ref_data, selfie_data)

        # Prepare response
        status = "error" if result.get("error", False) else "success"
        response = {
            "status": status,
            "match": result["match"],
            "similarity_score": result["similarity_score"],
            "message": result["message"]
        }

        return response

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")