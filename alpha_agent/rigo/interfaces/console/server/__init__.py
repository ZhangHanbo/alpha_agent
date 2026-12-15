"""Shared console request parsing."""

from json import JSONDecodeError

from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse


def http_error(detail, code=400):
    return HTTPException(code, detail)


async def json_body(request):
    try:
        return await request.json()
    except (JSONDecodeError, UnicodeError) as error:
        raise http_error("Request body must be valid JSON") from error


def query_after(params):
    try:
        return int(params.get("after", -1))
    except (TypeError, ValueError) as error:
        raise http_error("Invalid event cursor") from error


async def json_error(_request, error):
    return JSONResponse({"error": error.detail}, status_code=error.status_code)
