"""Generate, list and download PDF / DOCX inspection reports."""

from __future__ import annotations

from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import Response
from pydantic import BaseModel

from ...core.database import session_scope
from ...core.models import Inspection, Report
from ...core.repository import reports_df, save_report
from ..deps import CurrentUser, require
from ..util import records

router = APIRouter(tags=["reports"])

MIME = {
    "PDF": "application/pdf",
    "DOCX": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}


class ReportBody(BaseModel):
    fmt: str = "PDF"
    generated_by: str = ""


@router.post("/inspections/{inspection_id}/reports", status_code=201)
def generate(
    inspection_id: int, body: ReportBody, user: CurrentUser = Depends(require("report.generate")),
) -> dict:
    fmt = body.fmt.upper()
    if fmt not in MIME:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Format must be PDF or DOCX.")
    with session_scope() as session:
        if session.get(Inspection, inspection_id) is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Inspection not found.")
    by = body.generated_by.strip()[:120] or user.full_name
    if fmt == "PDF":
        from ...reporting.pdf import generate_pdf_for_inspection

        data, filename = generate_pdf_for_inspection(inspection_id, generated_by=by)
    else:
        from ...reporting.docx_report import generate_docx_for_inspection

        data, filename = generate_docx_for_inspection(inspection_id, generated_by=by)
    report_id = save_report(inspection_id, fmt=fmt, filename=filename, data=data, generated_by=by)
    return {"id": report_id, "filename": filename, "size_bytes": len(data), "fmt": fmt}


@router.get("/reports")
def list_reports(_: CurrentUser = Depends(require("inspection.view"))) -> list[dict]:
    return records(reports_df(), [
        "id", "report_ref", "fmt", "filename", "size_bytes", "generated_by", "created_at",
        "inspection_ref", "inspection_id",
    ])


@router.get("/reports/{report_id}/download")
def download(report_id: int, _: CurrentUser = Depends(require("inspection.view"))) -> Response:
    with session_scope() as session:
        r = session.get(Report, report_id)
        if r is None or r.file_data is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Report not found.")
        data, fmt, filename = r.file_data, r.fmt, r.filename
    return Response(data, media_type=MIME.get(fmt, "application/octet-stream"), headers={
        "Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename)}"
    })
