from fastapi import APIRouter, HTTPException, Query

from retrieval.isnad import draw

router = APIRouter(prefix="/isnad", tags=["Isnad"])


@router.get("")
def isnad_endpoint(ids: str, of: str = Query("", max_length=300)) -> dict:
    """The drawing of one narration's chains, for any page that shows it. `of` is a
    few of its words, for a record that holds many (a tafsir, a book)."""
    drawing = draw(ids, of)
    if drawing is None:
        raise HTTPException(status_code=404, detail="لا يوجد سند في هذا النص")
    source, labels = drawing
    return {"source": source, **labels}
