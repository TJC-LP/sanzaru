# SPDX-License-Identifier: MIT
"""Unit tests for LocalStorageBackend."""

import pathlib

import pytest

from sanzaru.security import O_NOFOLLOW
from sanzaru.storage.local import LocalStorageBackend
from sanzaru.storage.protocol import FileInfo, StorageBackend

# ------------------------------------------------------------------
# Protocol conformance
# ------------------------------------------------------------------


def test_local_storage_is_storage_backend():
    """LocalStorageBackend satisfies the StorageBackend runtime protocol."""
    backend = LocalStorageBackend(path_overrides={"video": pathlib.Path("/tmp")})
    assert isinstance(backend, StorageBackend)


# ------------------------------------------------------------------
# read
# ------------------------------------------------------------------


@pytest.mark.unit
async def test_read_existing_file(tmp_path):
    ref = tmp_path / "refs"
    ref.mkdir()
    (ref / "hero.png").write_bytes(b"PNG_BYTES")

    backend = LocalStorageBackend(path_overrides={"reference": ref})
    data = await backend.read("reference", "hero.png")
    assert data == b"PNG_BYTES"


@pytest.mark.unit
async def test_read_nonexistent_file(tmp_path):
    ref = tmp_path / "refs"
    ref.mkdir()

    backend = LocalStorageBackend(path_overrides={"reference": ref})
    with pytest.raises(ValueError, match="File not found"):
        await backend.read("reference", "nope.png")


@pytest.mark.unit
async def test_read_path_traversal(tmp_path):
    ref = tmp_path / "refs"
    ref.mkdir()

    backend = LocalStorageBackend(path_overrides={"reference": ref})
    with pytest.raises(ValueError, match="path traversal"):
        await backend.read("reference", "../../etc/passwd")


@pytest.mark.unit
async def test_read_rejects_symlink(tmp_path):
    ref = tmp_path / "refs"
    ref.mkdir()
    real = ref / "real.png"
    real.write_bytes(b"REAL")
    link = ref / "link.png"
    link.symlink_to(real)

    backend = LocalStorageBackend(path_overrides={"reference": ref})
    with pytest.raises(ValueError, match="symbolic link"):
        await backend.read("reference", "link.png")


# ------------------------------------------------------------------
# read_range
# ------------------------------------------------------------------


@pytest.mark.unit
async def test_read_range_basic(tmp_path):
    ref = tmp_path / "refs"
    ref.mkdir()
    (ref / "data.bin").write_bytes(b"0123456789ABCDEF")

    backend = LocalStorageBackend(path_overrides={"reference": ref})
    chunk = await backend.read_range("reference", "data.bin", offset=4, length=4)
    assert chunk == b"4567"


@pytest.mark.unit
async def test_read_range_from_start(tmp_path):
    ref = tmp_path / "refs"
    ref.mkdir()
    (ref / "data.bin").write_bytes(b"HELLO_WORLD")

    backend = LocalStorageBackend(path_overrides={"reference": ref})
    chunk = await backend.read_range("reference", "data.bin", offset=0, length=5)
    assert chunk == b"HELLO"


@pytest.mark.unit
async def test_read_range_past_end(tmp_path):
    ref = tmp_path / "refs"
    ref.mkdir()
    (ref / "data.bin").write_bytes(b"SHORT")

    backend = LocalStorageBackend(path_overrides={"reference": ref})
    chunk = await backend.read_range("reference", "data.bin", offset=3, length=100)
    assert chunk == b"RT"


@pytest.mark.unit
async def test_read_range_negative_offset(tmp_path):
    ref = tmp_path / "refs"
    ref.mkdir()
    (ref / "data.bin").write_bytes(b"DATA")

    backend = LocalStorageBackend(path_overrides={"reference": ref})
    with pytest.raises(ValueError, match="non-negative"):
        await backend.read_range("reference", "data.bin", offset=-1, length=4)


# ------------------------------------------------------------------
# write
# ------------------------------------------------------------------


@pytest.mark.unit
async def test_write_creates_file(tmp_path):
    vid = tmp_path / "vids"
    vid.mkdir()

    backend = LocalStorageBackend(path_overrides={"video": vid})
    display = await backend.write("video", "out.mp4", b"VIDEO_DATA")

    assert (vid / "out.mp4").read_bytes() == b"VIDEO_DATA"
    assert "out.mp4" in display


@pytest.mark.unit
async def test_write_path_traversal(tmp_path):
    vid = tmp_path / "vids"
    vid.mkdir()

    backend = LocalStorageBackend(path_overrides={"video": vid})
    with pytest.raises(ValueError, match="path traversal"):
        await backend.write("video", "../escape.mp4", b"BAD")


# ------------------------------------------------------------------
# write_stream
# ------------------------------------------------------------------


@pytest.mark.unit
async def test_write_stream(tmp_path):
    vid = tmp_path / "vids"
    vid.mkdir()

    async def chunks():
        yield b"chunk1"
        yield b"chunk2"
        yield b"chunk3"

    backend = LocalStorageBackend(path_overrides={"video": vid})
    display = await backend.write_stream("video", "streamed.mp4", chunks())

    assert (vid / "streamed.mp4").read_bytes() == b"chunk1chunk2chunk3"
    assert "streamed.mp4" in display


# ------------------------------------------------------------------
# list_files
# ------------------------------------------------------------------


@pytest.mark.unit
async def test_list_files_basic(tmp_path):
    ref = tmp_path / "refs"
    ref.mkdir()
    (ref / "a.png").write_bytes(b"A")
    (ref / "b.jpg").write_bytes(b"BB")
    (ref / "c.txt").write_bytes(b"CCC")

    backend = LocalStorageBackend(path_overrides={"reference": ref})
    files = await backend.list_files("reference")

    names = {f.name for f in files}
    assert names == {"a.png", "b.jpg", "c.txt"}
    assert all(isinstance(f, FileInfo) for f in files)


@pytest.mark.unit
async def test_list_files_with_extension_filter(tmp_path):
    ref = tmp_path / "refs"
    ref.mkdir()
    (ref / "a.png").write_bytes(b"A")
    (ref / "b.jpg").write_bytes(b"B")
    (ref / "c.txt").write_bytes(b"C")

    backend = LocalStorageBackend(path_overrides={"reference": ref})
    files = await backend.list_files("reference", extensions={".png", ".jpg"})

    names = {f.name for f in files}
    assert names == {"a.png", "b.jpg"}


@pytest.mark.unit
async def test_list_files_with_glob_pattern(tmp_path):
    ref = tmp_path / "refs"
    ref.mkdir()
    (ref / "cat_01.png").write_bytes(b"A")
    (ref / "cat_02.png").write_bytes(b"B")
    (ref / "dog_01.png").write_bytes(b"C")

    backend = LocalStorageBackend(path_overrides={"reference": ref})
    files = await backend.list_files("reference", pattern="cat*")

    names = {f.name for f in files}
    assert names == {"cat_01.png", "cat_02.png"}


# ------------------------------------------------------------------
# stat
# ------------------------------------------------------------------


@pytest.mark.unit
async def test_stat(tmp_path):
    ref = tmp_path / "refs"
    ref.mkdir()
    (ref / "img.png").write_bytes(b"12345")

    backend = LocalStorageBackend(path_overrides={"reference": ref})
    info = await backend.stat("reference", "img.png")

    assert info.name == "img.png"
    assert info.size_bytes == 5
    assert info.modified_timestamp > 0


@pytest.mark.unit
async def test_stat_nonexistent(tmp_path):
    ref = tmp_path / "refs"
    ref.mkdir()

    backend = LocalStorageBackend(path_overrides={"reference": ref})
    with pytest.raises(ValueError, match="File not found"):
        await backend.stat("reference", "nope.png")


# ------------------------------------------------------------------
# exists
# ------------------------------------------------------------------


@pytest.mark.unit
async def test_exists_true(tmp_path):
    ref = tmp_path / "refs"
    ref.mkdir()
    (ref / "img.png").write_bytes(b"X")

    backend = LocalStorageBackend(path_overrides={"reference": ref})
    assert await backend.exists("reference", "img.png") is True


@pytest.mark.unit
async def test_exists_false(tmp_path):
    ref = tmp_path / "refs"
    ref.mkdir()

    backend = LocalStorageBackend(path_overrides={"reference": ref})
    assert await backend.exists("reference", "nope.png") is False


@pytest.mark.unit
async def test_exists_symlink_returns_false(tmp_path):
    ref = tmp_path / "refs"
    ref.mkdir()
    real = ref / "real.png"
    real.write_bytes(b"REAL")
    link = ref / "link.png"
    link.symlink_to(real)

    backend = LocalStorageBackend(path_overrides={"reference": ref})
    assert await backend.exists("reference", "link.png") is False


@pytest.mark.unit
async def test_exists_traversal_returns_false(tmp_path):
    ref = tmp_path / "refs"
    ref.mkdir()

    backend = LocalStorageBackend(path_overrides={"reference": ref})
    assert await backend.exists("reference", "../../etc/passwd") is False


# ------------------------------------------------------------------
# local_path / local_tempfile
# ------------------------------------------------------------------


@pytest.mark.unit
async def test_local_path_yields_real_path(tmp_path):
    ref = tmp_path / "refs"
    ref.mkdir()
    real = ref / "img.png"
    real.write_bytes(b"DATA")

    backend = LocalStorageBackend(path_overrides={"reference": ref})
    async with backend.local_path("reference", "img.png") as p:
        assert isinstance(p, pathlib.Path)
        assert p == real.resolve()
        assert p.read_bytes() == b"DATA"


@pytest.mark.unit
async def test_local_tempfile_yields_dest_path(tmp_path):
    ref = tmp_path / "refs"
    ref.mkdir()

    backend = LocalStorageBackend(path_overrides={"reference": ref})
    async with backend.local_tempfile("reference", "new.png") as p:
        assert isinstance(p, pathlib.Path)
        p.write_bytes(b"WRITTEN")

    assert (ref / "new.png").read_bytes() == b"WRITTEN"


# ------------------------------------------------------------------
# resolve_display_path
# ------------------------------------------------------------------


@pytest.mark.unit
def test_resolve_display_path(tmp_path):
    ref = tmp_path / "refs"
    ref.mkdir()

    backend = LocalStorageBackend(path_overrides={"reference": ref})
    display = backend.resolve_display_path("reference", "img.png")

    assert display.endswith("img.png")
    assert str(ref) in display


# ------------------------------------------------------------------
# file_overrides (#38)
# ------------------------------------------------------------------


@pytest.mark.unit
async def test_file_override_reads_from_that_files_own_directory(tmp_path):
    """A batch spanning directories, resolved inside one backend instance.

    One CLI invocation installs a single backend and then reads its inputs
    concurrently, so per-file knowledge cannot live in a swappable override.
    """
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "episode.mp3").write_bytes(b"EPISODE")
    (b / "window.mp3").write_bytes(b"WINDOW")

    backend = LocalStorageBackend(
        path_overrides={"audio": a},
        file_overrides={("audio", "episode.mp3"): a, ("audio", "window.mp3"): b},
    )

    assert await backend.read("audio", "episode.mp3") == b"EPISODE"
    assert await backend.read("audio", "window.mp3") == b"WINDOW"
    assert await backend.exists("audio", "window.mp3")
    assert (await backend.stat("audio", "window.mp3")).size_bytes == len(b"WINDOW")


@pytest.mark.unit
async def test_a_file_without_an_override_still_uses_the_path_type_base(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "other.mp3").write_bytes(b"FROM_A")

    backend = LocalStorageBackend(path_overrides={"audio": a}, file_overrides={("audio", "far.mp3"): b})

    assert await backend.read("audio", "other.mp3") == b"FROM_A"


@pytest.mark.unit
async def test_file_override_still_refuses_traversal(tmp_path):
    """Per-file anchoring narrows the base; it does not relax validation.

    `validate_safe_path` runs against the file's own parent, so a name that
    climbs out of it is rejected exactly as it would be against the shared base.
    """
    a, secret = tmp_path / "a", tmp_path / "secret"
    a.mkdir()
    secret.mkdir()
    (secret / "key.txt").write_bytes(b"TOP_SECRET")

    backend = LocalStorageBackend(path_overrides={"audio": a}, file_overrides={("audio", "key.txt"): a})

    with pytest.raises(ValueError):
        await backend.read("audio", "../secret/key.txt")


@pytest.mark.unit
async def test_list_files_stays_directory_wide(tmp_path):
    """`list_files` has no filename to anchor to and must not follow overrides."""
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "here.mp3").write_bytes(b"x")
    (b / "elsewhere.mp3").write_bytes(b"x")

    backend = LocalStorageBackend(path_overrides={"audio": a}, file_overrides={("audio", "elsewhere.mp3"): b})

    assert [f.name for f in await backend.list_files("audio")] == ["here.mp3"]


@pytest.mark.unit
@pytest.mark.skipif(not O_NOFOLLOW, reason="the swap defence is O_NOFOLLOW; see TestPlantedSymlinksAreRefused")
class TestSymlinkSwapCannotEscapeTheMediaDir:
    """Containment is checked, then the file is opened by name — not atomic.

    A symlink already in place at validation time is caught by
    `validate_safe_path` resolving out of the base directory. The gap is the
    window *after* that: an attacker with write access inside the media dir
    renames a symlink onto the validated name before the open, and the server
    reads or truncates whatever it points at (CWE-367). These tests reproduce
    that ordering exactly — validation succeeds against a clean name, the swap
    lands, and O_NOFOLLOW is what has to refuse.
    """

    @pytest.fixture
    def media(self, tmp_path):
        path = tmp_path / "audio"
        path.mkdir()
        return path

    @staticmethod
    def _win_the_race(mocker, media, filename, target):
        """Let validation pass, then plant the symlink before the open."""
        real = media / filename

        def validate_then_swap(base, name, *, allow_create=False):
            real.symlink_to(target)
            return real

        mocker.patch("sanzaru.storage.local.check_not_symlink")
        mocker.patch("sanzaru.storage.local.validate_safe_path", side_effect=validate_then_swap)

    async def test_a_write_cannot_follow_a_swapped_in_symlink(self, media, tmp_path, mocker):
        storage = LocalStorageBackend(path_overrides={"audio": media})
        victim = tmp_path / "victim.txt"
        victim.write_text("original")
        self._win_the_race(mocker, media, "out.mp3", victim)

        with pytest.raises(ValueError, match="Refusing to follow a symbolic link"):
            await storage.write("audio", "out.mp3", b"attacker bytes")

        assert victim.read_text() == "original"

    async def test_a_read_cannot_follow_a_swapped_in_symlink(self, media, tmp_path, mocker):
        storage = LocalStorageBackend(path_overrides={"audio": media})
        secret = tmp_path / "secret.txt"
        secret.write_text("private")
        self._win_the_race(mocker, media, "clip.mp3", secret)

        with pytest.raises(ValueError, match="Refusing to follow a symbolic link"):
            await storage.read("audio", "clip.mp3")

    async def test_a_dangling_symlink_is_not_created_through(self, media, tmp_path, mocker):
        """The write case the old `exists() and is_symlink()` guard let through."""
        storage = LocalStorageBackend(path_overrides={"audio": media})
        target = tmp_path / "not_yet.txt"
        self._win_the_race(mocker, media, "out.mp3", target)

        with pytest.raises(ValueError, match="Refusing to follow a symbolic link"):
            await storage.write("audio", "out.mp3", b"data")

        assert not target.exists()

    async def test_ordinary_files_still_round_trip(self, media):
        storage = LocalStorageBackend(path_overrides={"audio": media})
        await storage.write("audio", "fine.mp3", b"hello")
        assert await storage.read("audio", "fine.mp3") == b"hello"


@pytest.mark.unit
class TestPlantedSymlinksAreRefusedBeforeTheOpen:
    """The other layer, unmocked: a link already in place when the call starts.

    `TestSymlinkSwapCannotEscapeTheMediaDir` mocks out both validators to show
    what O_NOFOLLOW contributes on its own. These keep the pre-open check pinned
    independently — it is the only defence on a platform without O_NOFOLLOW,
    which is why `write`/`write_stream` call it and not just the readers. The
    link's target sits *inside* the media dir so `validate_safe_path` accepts
    it; only the symlink check can refuse.
    """

    @pytest.fixture
    def media(self, tmp_path):
        path = tmp_path / "audio"
        path.mkdir()
        return path

    @pytest.fixture
    def planted(self, media):
        victim = media / "simrun_abcd1234.json"
        victim.write_bytes(b'{"manifest": true}')
        (media / "out.mp3").symlink_to(victim)
        return victim

    async def test_write_refuses_a_planted_link(self, media, planted):
        storage = LocalStorageBackend(path_overrides={"audio": media})
        with pytest.raises(ValueError, match="cannot be a symbolic link"):
            await storage.write("audio", "out.mp3", b"attacker")
        assert planted.read_bytes() == b'{"manifest": true}'

    async def test_write_stream_refuses_a_planted_link(self, media, planted):
        storage = LocalStorageBackend(path_overrides={"audio": media})

        async def chunks():
            yield b"attacker"

        with pytest.raises(ValueError, match="cannot be a symbolic link"):
            await storage.write_stream("audio", "out.mp3", chunks())
        assert planted.read_bytes() == b'{"manifest": true}'

    async def test_read_refuses_a_planted_link(self, media, planted):
        storage = LocalStorageBackend(path_overrides={"audio": media})
        with pytest.raises(ValueError, match="cannot be a symbolic link"):
            await storage.read("audio", "out.mp3")

    async def test_write_is_refused_even_without_o_nofollow(self, media, planted, mocker):
        """What Windows gets: the opener is a no-op there, so the pre-check has to hold alone."""
        mocker.patch("sanzaru.security.O_NOFOLLOW", 0)
        storage = LocalStorageBackend(path_overrides={"audio": media})
        with pytest.raises(ValueError, match="cannot be a symbolic link"):
            await storage.write("audio", "out.mp3", b"attacker")
        assert planted.read_bytes() == b'{"manifest": true}'


@pytest.mark.anyio
async def test_check_writable_refuses_what_write_would_and_writes_nothing(tmp_path):
    backend = LocalStorageBackend(path_overrides={"audio": tmp_path})
    (tmp_path / "taken").mkdir()
    for name in ("../../x.mp3", "missing/x.mp3", "taken"):
        with pytest.raises(ValueError):
            await backend.check_writable("audio", name)
    await backend.check_writable("audio", "fine.mp3")
    assert [f.name for f in tmp_path.iterdir()] == ["taken"]


@pytest.mark.anyio
async def test_check_writable_refuses_a_planted_link(tmp_path):
    (tmp_path / "x.mp3").symlink_to(tmp_path / "elsewhere.mp3")
    with pytest.raises(ValueError):
        await LocalStorageBackend(path_overrides={"audio": tmp_path}).check_writable("audio", "x.mp3")
