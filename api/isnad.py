from fastapi import APIRouter, HTTPException

from retrieval.isnad import draw

router = APIRouter(prefix="/isnad", tags=["Isnad"])


@router.get("")
def isnad_endpoint(ids: str) -> dict:
    """The drawing of one hadith's chains, for any page that shows the hadith."""
    drawing = draw(ids)
    if drawing is None:
        raise HTTPException(status_code=404, detail="لا توجد أسانيد لهذا الحديث")
    source, labels = drawing
    return {"source": source, **labels}
