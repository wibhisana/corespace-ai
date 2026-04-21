import cv2
import numpy as np
from deepface import DeepFace
from typing import Union, Tuple
import tempfile
import os


class FaceService:
    """
    Service class for face verification using DeepFace library.
    """

    @staticmethod
    def _is_live(image: np.ndarray) -> bool:
        """
        Basic liveness detection using variance of Laplacian.
        Returns True if the image is not too blurry (indicating potential liveness).
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        variance = cv2.Laplacian(gray, cv2.CV_64F).var()
        # Threshold for blurriness; adjust based on testing
        return variance > 100.0

    @staticmethod
    def _load_image(image_data: Union[bytes, str]) -> np.ndarray:
        """
        Load image from bytes or file path.
        """
        if isinstance(image_data, bytes):
            nparr = np.frombuffer(image_data, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        else:
            image = cv2.imread(image_data)
        if image is None:
            raise ValueError("Invalid image data")
        return image

    @staticmethod
    def verify_faces(reference_image: Union[bytes, str], selfie_image: Union[bytes, str]) -> dict:
        """
        Verify if two images match using DeepFace.

        Args:
            reference_image: Reference image as bytes or file path.
            selfie_image: Selfie image as bytes or file path.

        Returns:
            dict: {"match": bool, "similarity_score": float, "message": str, "error": bool}
        """
        try:
            # Load images
            ref_img = FaceService._load_image(reference_image)
            selfie_img = FaceService._load_image(selfie_image)

            # Basic liveness check
            if not FaceService._is_live(ref_img):
                return {"match": False, "similarity_score": 0.0, "message": "Reference image appears blurry or static", "error": True}
            if not FaceService._is_live(selfie_img):
                return {"match": False, "similarity_score": 0.0, "message": "Selfie image appears blurry or static", "error": True}

            # Save to temporary files for DeepFace
            with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as ref_temp:
                cv2.imwrite(ref_temp.name, ref_img)
                ref_path = ref_temp.name
            with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as selfie_temp:
                cv2.imwrite(selfie_temp.name, selfie_img)
                selfie_path = selfie_temp.name

            try:
                # Perform verification
                result = DeepFace.verify(img1_path=ref_path, img2_path=selfie_path, enforce_detection=False)

                # Clean up temp files
                os.unlink(ref_path)
                os.unlink(selfie_path)

                if not result.get("face_found_in_image", True):
                    return {"match": False, "similarity_score": 0.0, "message": "No face detected in one or both images", "error": True}

                match = result["verified"]
                similarity = 1 - result["distance"]  # Convert distance to similarity score
                message = "Faces match" if match else "Faces do not match"

                return {"match": match, "similarity_score": similarity, "message": message, "error": False}

            except Exception as e:
                # Clean up temp files
                os.unlink(ref_path)
                os.unlink(selfie_path)
                raise e

        except Exception as e:
            return {"match": False, "similarity_score": 0.0, "message": f"Verification failed: {str(e)}", "error": True}