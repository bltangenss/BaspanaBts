"""Isolated Bishkek photo experiment. No uploads are saved in valuation history."""
from __future__ import annotations

import json
from pathlib import Path
import threading

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from starlette.datastructures import UploadFile
from starlette.concurrency import run_in_threadpool

MAX_PHOTO_BYTES = 8 * 1024 * 1024
MAX_REQUEST_BYTES = MAX_PHOTO_BYTES + 65536


class PhotoBodyLimit:
    """Bound streamed bodies before multipart parsing, including chunked uploads."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http' or scope.get('path') != '/api/photo/predict':
            return await self.app(scope, receive, send)
        chunks, size = [], 0
        while True:
            message = await receive()
            if message['type'] == 'http.disconnect':
                return
            chunk = message.get('body', b'')
            size += len(chunk)
            if size > MAX_REQUEST_BYTES:
                return await JSONResponse({'detail': 'PHOTO_TOO_LARGE'}, status_code=413)(scope, receive, send)
            chunks.append(chunk)
            if not message.get('more_body', False):
                break
        body = b''.join(chunks)
        delivered = False

        async def replay():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {'type': 'http.request', 'body': body, 'more_body': False}
            return await receive()

        await self.app(scope, replay, send)


def photo_router(artifact_dir: Path, predictor_factory=None):
    router = APIRouter(prefix='/api/photo')
    initialization = threading.Lock()
    inference = threading.Lock()
    predictor = None

    def runtime():
        nonlocal predictor
        with initialization:
            if predictor is None:
                try:
                    if predictor_factory is None:
                        from ml.photo_model import PhotoPredictor
                        predictor = PhotoPredictor(artifact_dir)
                    else:
                        predictor = predictor_factory()
                except (ImportError, OSError, ValueError, KeyError, RuntimeError):
                    raise HTTPException(503, 'PHOTO_MODEL_UNAVAILABLE') from None
        return predictor

    @router.get('/meta')
    def meta():
        return runtime().meta()

    @router.get('/examples/{example_id}/image')
    def example(example_id: str):
        rt = runtime()
        if example_id not in {str(row['id']) for row in rt.meta().get('examples', [])}:
            raise HTTPException(404, 'PHOTO_EXAMPLE_NOT_FOUND')
        try:
            path = Path(rt.example_path(example_id)).resolve()
            if not path.is_relative_to(artifact_dir.resolve()) or not path.is_file():
                raise ValueError('Invalid example path')
        except (KeyError, ValueError, OSError):
            raise HTTPException(404, 'PHOTO_EXAMPLE_NOT_FOUND') from None
        return FileResponse(path, media_type='image/jpeg')

    @router.post('/predict')
    async def predict(request: Request):
        async with request.form(max_files=1, max_fields=1, max_part_size=32768) as form:
            if set(form.keys()) != {'photo', 'features'} or len(form.multi_items()) != 2:
                raise HTTPException(422, 'INVALID_FEATURES')
            photo, raw = form['photo'], form['features']
            if not isinstance(photo, UploadFile) or not isinstance(raw, str):
                raise HTTPException(422, 'INVALID_PHOTO')
            if photo.content_type not in {'image/jpeg', 'image/png', 'image/webp'}:
                raise HTTPException(422, 'PHOTO_FORMAT_UNSUPPORTED')
            content = await photo.read(MAX_PHOTO_BYTES + 1)
            if len(content) > MAX_PHOTO_BYTES:
                raise HTTPException(413, 'PHOTO_TOO_LARGE')
            if not content:
                raise HTTPException(422, 'INVALID_PHOTO')
            try:
                features = json.loads(raw)
                if not isinstance(features, dict) or set(features) != {'area_m2', 'rooms', 'floor', 'total_floors'}:
                    raise ValueError()
            except (ValueError, TypeError):
                raise HTTPException(422, 'INVALID_FEATURES') from None
            rt = await run_in_threadpool(runtime)
            if not inference.acquire(blocking=False):
                raise HTTPException(429, 'PHOTO_BUSY')
            try:
                result = await run_in_threadpool(rt.predict, content, features)
                result.setdefault('photo_sha256', result.get('image_sha256'))
                return result
            except (ValueError, TypeError, OSError):
                raise HTTPException(422, 'INVALID_PHOTO_OR_FEATURES') from None
            finally:
                inference.release()

    return router
