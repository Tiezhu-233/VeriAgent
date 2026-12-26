import hashlib
import hmac
from io import BytesIO
from uuid import uuid4

from fastapi import APIRouter, Depends, Header, HTTPException, Query, UploadFile
from PIL import Image, UnidentifiedImageError

from .schemas import CheckRequest


def routes(jobs, keys, enqueue):
    router = APIRouter(prefix="/v1")

    def caller(authorization: str = Header("")):
        for token in keys:
            if token and hmac.compare_digest(authorization.encode(), ("Bearer " + token).encode()):
                return hashlib.sha256(token.encode()).hexdigest()
        raise HTTPException(401, "authentication required")

    @router.post("/images", status_code=201)
    def image(file: UploadFile, owner=Depends(caller)):
        data = file.file.read(5 * 1024 * 1024 + 1)
        if len(data) > 5 * 1024 * 1024:
            raise HTTPException(413)
        key = uuid4().hex
        path = jobs.path.parent / "images" / (key + ".png")
        try:
            with Image.open(BytesIO(data), formats=["PNG", "JPEG", "WEBP"]) as img:
                if img.width * img.height > 12_000_000 or getattr(img, "n_frames", 1) != 1:
                    raise HTTPException(422)
                path.parent.mkdir(exist_ok=True)
                img.convert("RGB").save(path)
        except (Image.DecompressionBombError, ValueError, OSError, UnidentifiedImageError):
            raise HTTPException(422, "invalid image") from None
        jobs.register(owner, key, path)
        return {"image_id": key}

    @router.post("/checks", status_code=202)
    def submit(
        req: CheckRequest,
        owner=Depends(caller),
        idempotency_key: str = Header(min_length=1, max_length=128),
    ):
        if req.image_id:
            jobs.image(owner, req.image_id)
        key, new = jobs.submit(owner, idempotency_key, req.model_dump(mode="json"))
        if new:
            enqueue(key)
        return {"job_id": key}

    @router.get("/checks/{job_id}")
    def get(job_id: str, owner=Depends(caller)):
        return jobs.get(owner, job_id)

    @router.get("/checks/{job_id}/events")
    def events(
        job_id: str,
        owner=Depends(caller),
        after: int = Query(0, ge=0),
        limit: int = Query(100, ge=1, le=500),
    ):
        return jobs.events(owner, job_id, after, limit)

    @router.post("/checks/{job_id}/cancel")
    def cancel(job_id: str, owner=Depends(caller)):
        return jobs.cancel(owner, job_id)

    return router
