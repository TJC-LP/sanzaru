"""`create_image(filename=)`: refused early when unusable, kept by OpenAI, honoured by every later download."""

import base64
import io

import pytest
from openai._types import omit
from PIL import Image

from sanzaru.storage.factory import set_storage_backend
from sanzaru.storage.local import LocalStorageBackend
from sanzaru.tools.image import create_image, download_image

pytestmark = pytest.mark.integration


@pytest.fixture
def images(tmp_path):
    set_storage_backend(LocalStorageBackend(path_overrides={"reference": tmp_path}))
    yield tmp_path
    set_storage_backend(None)


@pytest.fixture
def client(mocker):
    client = mocker.AsyncMock()
    client.responses.create.return_value = mocker.Mock(id="resp_1", status="queued", created_at=1.0)
    mocker.patch("sanzaru.tools.image.get_client", return_value=client)
    return client


def _finished(mocker, metadata):
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4)).save(buffer, format="PNG")
    call = mocker.Mock(type="image_generation_call", result=base64.b64encode(buffer.getvalue()).decode())
    return mocker.Mock(output=[call], metadata=metadata)


async def test_the_name_travels_with_the_job(images, client, mocker):
    job = await create_image("a logo", filename="logo.png")
    assert job["filename"] == "logo.png"
    metadata = client.responses.create.call_args.kwargs["metadata"]
    client.responses.retrieve.return_value = _finished(mocker, metadata)
    assert (await download_image("resp_1"))["filename"] == "logo.png"
    assert (await download_image("resp_1", filename="other.png"))["filename"] == "other.png"
    assert {p.name for p in images.iterdir()} == {"logo.png", "other.png"}


async def test_without_a_name_nothing_changes(images, client):
    assert "filename" not in await create_image("a logo")
    assert client.responses.create.call_args.kwargs["metadata"] is omit


@pytest.mark.parametrize(
    ("filename", "output_format"),
    [
        ("logo", None),
        ("logo.jpg", None),
        ("logo.png", "jpeg"),
        ("../logo.png", None),
        ("a/b.png", None),
        (".png", None),
    ],
)
async def test_an_unusable_name_is_refused_before_the_job_is_billed(images, client, filename, output_format):
    config = {"type": "image_generation", "output_format": output_format} if output_format else None
    with pytest.raises(ValueError, match="filename"):
        await create_image("a logo", tool_config=config, filename=filename)
    client.responses.create.assert_not_called()


@pytest.mark.parametrize("name", ["../evil.png", "evil.html", 3])
async def test_a_planted_name_is_ignored(images, client, mocker, name):
    client.responses.retrieve.return_value = _finished(mocker, {"sanzaru_filename": name})
    assert (await download_image("resp_1"))["filename"].startswith("img_")
