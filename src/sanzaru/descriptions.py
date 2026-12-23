# SPDX-License-Identifier: MIT
"""Tool descriptions for MCP server.

These descriptions are LLM-facing and optimized for Claude and other AI assistants
to understand how to use each tool effectively.
"""

# ==================== SERVER INSTRUCTIONS ====================
# Sent once per connection (initialize / server/discover), ahead of every tool
# description, so it carries only the cross-tool guidance a model needs before
# it picks a tool. Kept short on purpose: clients may truncate long instructions,
# and anything tool-specific belongs in that tool's own description.

SERVER_INSTRUCTIONS = """Sanzaru generates and inspects media: video (Higgsfield), images, speech, and podcasts.
Detail lives in skills: `sanzaru-mcp` (tool workflows), `prompt-guidance` (video and image
prompts), `podcast-production` (podcast scripts).

Podcasts: `generate_podcast`, for a script or just a topic (write the script yourself).
Prefer ElevenLabs on eleven_v4, config.render_mode "dialogue", verify=true; else OpenAI.
`simulate_podcast` is EXPERIMENTAL (unscripted, the most expensive tool): only when the
user explicitly wants an unscripted conversation; `dry_run` first, `max_cost_usd` set.

Images: `generate_image` for one image (synchronous). `create_image` starts a background
job, for several images or refinement chains (previous_response_id); collect ids with one
`wait_for` call. Video (Higgsfield; default Seedance 2.5): `create_video`, `edit_video` or
`extend_video`, then `wait_for([id], download=true)`. Jobs are priced before submit; set
`max_cost_usd`, and `dry_run` prices for free. An edit bills the source clip's length. With a
reference image, prompt only the motion. Never loop on get_*_status.

Check output with `inspect_image` / `inspect_video_frame`; present it with `view_media`."""

#: Appended to SERVER_INSTRUCTIONS when SANZARU_TASKS is on.
TASKS_INSTRUCTIONS = """

Tasks: on a client with MCP tasks, slow calls (video, create_image, podcasts) return a task
and the client delivers the result: skip wait_for and get_*_status, never re-submit. When one
lands, inspect its `file`, then view_media it."""


# ==================== VIDEO TOOL DESCRIPTIONS ====================

CREATE_VIDEO = """Start a video generation job on Higgsfield and return its id (hf_…) at once.

Text-to-video from a prompt, or image-to-video when reference_image is given. The job
renders in the background: next, call wait_for([id], download=true) — one call that
waits server-side and saves the finished file. Never loop on get_video_status.

**Models** (model=; default "seedance-2.5"):
- seedance-2.5: best quality, 4-30 s, 480p|720p, native audio, 6 aspect ratios; also
  powers edit_video / extend_video. ~$0.26 per second at 720p, ~$0.12/s at 480p.
- kling-3.0-std | kling-3.0-pro | kling-3.0-4k: 3-15 s, 16:9|9:16|1:1, native audio,
  start + end frame. ~$0.54 / $0.72 / $1.58 for 5 s (std/pro: a third less with audio off). Resolution is set by the tier.
- kling-3.0-turbo: fastest, ~$0.42-0.52 for 5 s; no end frame or audio switch.
- Any other Higgsfield catalog model by its full id ("vendor/model/operation"); common
  arguments are mapped best-effort and extra= carries model-specific ones.

**Cost.** Every job is priced before it is submitted and the price comes back in
`cost`. Pass max_cost_usd to refuse anything over budget (nothing is uploaded or
charged), and dry_run=true to validate and price without submitting. Seedance at
720p for 10 s is about $4.60 — use 480p or a shorter clip for drafts.

**With a reference image**, the image already fixes the subject, framing and style:
prompt ONLY the motion and camera ("she turns and smiles; slow push-in"). Framing
follows the image (aspect_ratio is refused) — crop it first with
prepare_reference_image(aspect_ratio=...) to choose the shape.

Parameters:
- prompt: What happens (required; motion-only with a reference image)
- model: See above. Default "seedance-2.5"
- duration: Seconds, within the model's range. Default: the model's (5)
- aspect_ratio: Text-to-video only. "16:9", "4:3", "1:1", "3:4", "9:16", "21:9"
- resolution: "480p" | "720p" where the model offers a choice
- audio: Generate a soundtrack. Default: the model's (on)
- reference_image: Start frame — a file from list_reference_images, or the hf_… id of
  a completed job
- end_image: Optional last frame (needs reference_image)
- extra: Model-specific parameters, e.g. {"bitrate_mode": "standard"} for Seedance,
  {"cfg_scale": 0.7} for Kling
- max_cost_usd: Refuse if the estimate is higher (recommended above a few dollars)
- dry_run: Price and validate only

Returns: id (hf_…, None for a dry run), status, model, slug, operation, cost
{usd, credits, basis, usd_after_discount, ...}, arguments."""

EDIT_VIDEO = """Re-render an existing video per a prompt (Seedance 2.5): restyle it, change the
scene or a subject, while keeping its motion, length and framing. Returns an hf_… id;
then wait_for([id], download=true).

**Billed for the source's length** (rounded up to a whole second) at Seedance's
video-input rate: ~$0.33/s at 720p, ~$0.14/s at 480p, so a 5 s clip ≈ $1.63. Pass max_cost_usd, or dry_run=true to see the price first.

Parameters:
- prompt: The change to make (required)
- source_video: An MP4 from list_local_videos, or the hf_… id of a completed job
  (reuses its output directly — no download needed)
- model: Default "seedance-2.5" (the only curated model with edit)
- resolution: "480p" | "720p"
- audio: Regenerate the soundtrack. Default on
- reference_images: Images from list_reference_images to guide the edit
- extra: e.g. {"bitrate_mode": "standard"}
- max_cost_usd, dry_run: as in create_video"""

EXTEND_VIDEO = """Continue an existing video by `duration` seconds (Seedance 2.5). Returns an hf_…
id; then wait_for([id], download=true).

**Only the added seconds are billed**, at Seedance's video-input rate: ~$0.33/s at
720p, ~$0.14/s at 480p, so adding 5 s ≈ $1.63.
Pass max_cost_usd, or dry_run=true to see the price first.

Parameters:
- prompt: What happens next (required)
- source_video: An MP4 from list_local_videos, or the hf_… id of a completed job
- duration: Seconds to add, 4-30. Default 5
- model: Default "seedance-2.5"
- resolution: "480p" | "720p"
- audio: Default on
- reference_images: Images to guide the continuation
- extra, max_cost_usd, dry_run: as in create_video"""

GET_VIDEO_STATUS = """One status check of a video job (hf_…).

A one-off look. To wait for completion use wait_for([id], download=true) instead of
calling this repeatedly — it waits server-side and saves the file in the same call.

Returns: id, status ("queued" | "in_progress" | "completed" | "failed" | "nsfw" |
"canceled"), done, error, video_url (Higgsfield keeps outputs about 7 days)."""

DOWNLOAD_VIDEO = """Save a completed video job's output into the video directory.

Usually unnecessary: wait_for(..., download=true) already saves it. Use this for a
custom filename or a job that finished in an earlier call. Higgsfield keeps outputs
for about 7 days, so download anything worth keeping.

Parameters:
- video_id: The hf_… id (required)
- filename: Optional name (defaults to <id>.mp4)

Returns: filename, format. Then view_media(media_type="video", filename=...)."""

CANCEL_VIDEO = """Cancel a video job that is still queued; the cost is refunded.

A job that has started rendering cannot be canceled (the call errors and the job
continues). Higgsfield usually starts a job within seconds (measured 2026-09-28: a
Kling Turbo job was in_progress ~2 s after submit), so cancel mostly helps when its
queue is backed up — check the price with dry_run *before* submitting instead.

Parameters:
- video_id: The hf_… id (required)"""

LIST_LOCAL_VIDEOS = """List locally downloaded video files with filtering and sorting.

Use this to discover what video files are in the video directory — videos saved by
wait_for(download=true) / download_video, or placed there by other means.

Parameters:
- pattern: Glob pattern to filter filenames (e.g., "hf_*.mp4", "*.webm"). Default: all files
- file_type: Filter by type: "mp4", "webm", "mov", or "all". Default: "all"
- sort_by: Sort results by "name", "size", or "modified". Default: "modified"
- order: "desc" for newest/largest/Z-A first, "asc" for oldest/smallest/A-Z. Default: "desc"
- limit: Max results to return. Default: 50

Returns list of VideoFile objects with: filename, size_bytes, modified_timestamp, file_type.

Example workflow:
1. list_local_videos(file_type="mp4") -> find downloaded MP4 videos
2. view_media(media_type="video", filename="my_video.mp4") -> watch it"""


# ==================== REFERENCE IMAGE TOOL DESCRIPTIONS ====================

LIST_REFERENCE_IMAGES = """Search and list reference images (the IMAGE_PATH directory).

Reference images are inputs: the start (and end) frame for
create_video(reference_image=..., end_image=...), reference images for
edit_video / extend_video, and input images for create_image / edit_image.
Any size works — for video, the output framing follows the image, so reshape it
first with prepare_reference_image(aspect_ratio=...) to choose the frame.

Parameters:
- pattern: Glob pattern to filter filenames (e.g., "cat*.png", "*.jpg"). Default: all files
- file_type: Filter by type: "jpeg", "png", "webp", or "all". Default: "all"
- sort_by: Sort results by "name", "size", or "modified". Default: "modified"
- order: "desc" for newest/largest/Z-A first, "asc" for oldest/smallest/A-Z. Default: "desc"
- limit: Max results to return. Default: 50

Returns list of ReferenceImage objects with: filename, size_bytes, modified_timestamp, file_type.

Example workflow:
1. list_reference_images(pattern="dog*", file_type="png") -> find dog images
2. create_video(prompt="the dog shakes off water; slow push-in", reference_image="dog.png")"""

PREPARE_REFERENCE_IMAGE = """Reshape a reference image to a target aspect ratio (or exact size) before animating it.

Image-to-video takes no aspect ratio: the video's framing follows the start image.
So this is how you choose the frame shape — crop a square photo to 9:16 for a
vertical clip, or to 21:9 for a letterbox shot — before
create_video(reference_image=...). Also useful to make an end_image match the
start frame's shape. The original is preserved; a new copy is written.

Parameters:
- input_filename: Source image filename in IMAGE_PATH (required)
- aspect_ratio: "16:9", "4:3", "1:1", "3:4", "9:16" or "21:9" — sized to the 720p frame
  (e.g. 16:9 -> 1280x720, 9:16 -> 720x1280)
- size: Exact "WIDTHxHEIGHT" instead (each edge 64-4096). Pass aspect_ratio OR size
- output_filename: Custom output filename (optional, defaults to "{original_name}_{width}x{height}.png")
- resize_mode: How to reach the target shape (default: "crop")
  * "crop": Scale to cover, center-crop the excess (no distortion; may lose edges)
  * "pad": Scale to fit, add black bars (no distortion; keeps the whole image)
  * "rescale": Stretch/squash to the exact shape (may distort)

Returns PrepareResult with: output_filename, original_size, target_size, resize_mode

Check the crop kept the subject with inspect_image before spending a render on it.

Example workflow:
1. list_reference_images() -> find "photo.jpg"
2. prepare_reference_image("photo.jpg", aspect_ratio="9:16") -> "photo_720x1280.png"
3. create_video(prompt="...", reference_image="photo_720x1280.png")"""


# ==================== IMAGE GENERATION TOOL DESCRIPTIONS ====================

# Shared fragments referenced by CREATE_IMAGE, GENERATE_IMAGE, and EDIT_IMAGE
# below to avoid repeating the same model list and size guidance three times.

_IMAGE_MODELS_SUMMARY = """**Image generation models:**
- gpt-image-2.6-flare: DEFAULT for generation — the fastest everyday images
  (about six seconds at quality "low"). Transparent backgrounds and the
  "xhigh"/"max" quality levels.
- gpt-image-2.6-sunburst: DEFAULT for edit_image — more detail and consistency
  across edits at quality "medium" or "high". Same capabilities as flare.
  Like gpt-image-2, both 2.6 variants always process inputs at high fidelity
  (no input_fidelity knob).
- gpt-image-2.5-flare / gpt-image-2.5-sunburst: Previous generation, same
  capabilities and token rates as 2.6.
- gpt-image-2: Older flagship, shuts down 2027-02-10 — prefer 2.6. Any valid
  resolution, always high input fidelity, no transparent backgrounds or xhigh/max.
gpt-image-1, gpt-image-1.5, gpt-image-1-mini and dall-e-* are shut down; the
API rejects them. For a fast, cheap draft use the default with quality "low"."""

_IMAGE_SIZE_GUIDANCE = """**Sizes (gpt-image-2.6, gpt-image-2.5 and gpt-image-2):**
Recommended (reliable results): "1024x1024", "1024x1536" / "1536x1024"
(portrait / landscape), "2048x2048", "2560x1440" / "1440x2560" (2K — OpenAI's
upper reliability ceiling).
Experimental: "3840x2160" / "2160x3840" (4K). Results more variable and the
client memory / decode cost climbs fast. Prefer 2K or smaller unless the user
explicitly asks for 4K.

Both families also accept any resolution that satisfies all of: max edge
≤ 3840px, both edges multiples of 16, long:short ratio ≤ 3:1, and
655,360 ≤ total pixels ≤ 8,294,400. Pass "auto" to let the model pick."""


CREATE_IMAGE = (
    """Start a BACKGROUND image job (Responses API) and return its id immediately.

**create_image vs generate_image** — the names say little, so:
- generate_image: synchronous. One call, and the finished image is saved. Use it for any
  single image; it is the default.
- create_image (this one): asynchronous. Returns a `resp_...` id at once, and the image
  renders in the background. Use it when you need several images at once (start them all,
  then collect them with ONE wait_for call), or an iterative refinement chain
  (previous_response_id carries the prior image and conversation forward).

Collect results with wait_for([id, ...], download=true) — it waits server-side for every id
together and saves each finished image. Do not loop on get_image_status.

Creates images from text prompts OR edits existing images by providing reference images.

**Text-only generation (no input_images):**
- Generates image from scratch based on prompt

**Image editing (with input_images):**
- Modifies existing images based on prompt
- Combines multiple images into new composition
- First image receives highest detail preservation
- Prompt describes desired changes, not what's already in images

Parameters:
- prompt: Text description (required)
  * Without input_images: Describe what to generate
  * With input_images: Describe what changes to make
- model: Mainline model that drives the image tool (reads the prompt, calls the tool,
  revises the prompt). One of "gpt-6.2-astra" (default, flagship), "gpt-6.2-sol",
  "gpt-6.1-terra" (balanced cost), "gpt-6-luna" (cheapest). Its tokens bill on top
  of the image, but an image turn is a few hundred tokens, so the difference is cents.
- tool_config: Optional ImageGeneration configuration object (optional)
  * Image model defaults to gpt-image-2.6-flare when "model" is omitted
  * Supports all fields: model, size, quality, moderation, input_fidelity, action, etc.
  * MCP library handles serialization automatically
  * See examples below for common configurations
- previous_response_id: Refine previous image iteratively (optional)
- input_images: List of filenames from IMAGE_PATH (optional)
  * Example: ["cat.png"] or ["lotion.jpg", "soap.png", "bomb.jpg"]
  * Use list_reference_images() to discover available images
  * Supported formats: JPEG, PNG, WEBP
- mask_filename: PNG with alpha channel for inpainting (optional)
  * Defines which region of first input image to edit
  * Transparent = edit this area, black = keep original
  * Requires input_images parameter
- filename: Name to save the finished image under, e.g. "logo_blue.png" (optional). Set it when
  starting several at once, to tell them apart. The extension must match output_format (png)

"""
    + _IMAGE_MODELS_SUMMARY
    + "\n\n"
    + _IMAGE_SIZE_GUIDANCE
    + """

**Other tool_config fields (all optional):**
- quality: "low", "medium", "high", or "auto"; gpt-image-2.6 and 2.5 also accept "xhigh" and "max"
  (raises on other models)
- moderation: "auto" (default) or "low"
- background: "auto", "opaque", or "transparent" (transparent NOT supported on gpt-image-2 — raises;
  gpt-image-2.6 and 2.5 support it with png/webp output)
- input_fidelity: no effect on any current model — gpt-image-2, 2.5 and 2.6 always use high fidelity,
  so sanzaru strips it. Accepted only so existing calls keep working.
- output_format: "png", "jpeg", or "webp"
- action: "auto" (default), "generate", or "edit" — force a mode when an image is in context
- partial_images: 0-3 — stream partial images during generation

Common tool_config examples:

Maximum quality with gpt-image-2.6:
  tool_config={"type": "image_generation", "model": "gpt-image-2.6-flare", "quality": "max"}

Precision edit with gpt-image-2.6-sunburst (inputs are always high fidelity):
  tool_config={"type": "image_generation", "model": "gpt-image-2.6-sunburst", "action": "edit"}

2K landscape:
  tool_config={"type": "image_generation", "size": "2560x1440"}

Transparent PNG (default model supports it):
  tool_config={"type": "image_generation", "background": "transparent", "output_format": "png"}

Fast draft:
  tool_config={"type": "image_generation", "quality": "low"}

Lower content moderation:
  tool_config={"type": "image_generation", "moderation": "low"}

Force a fresh image even when one is in context:
  tool_config={"type": "image_generation", "action": "generate"}

Workflows:

1. Text-only generation (recommended):
   create_image("sunset over mountains")  # gpt-image-2.6-flare

2. Single image editing:
   create_image("add a flamingo to the pool", input_images=["lounge.png"])

3. Multi-image composition:
   create_image("gift basket with all these items", input_images=["lotion.png", "soap.png", "bomb.jpg"])

4. Logo placement (inputs are always processed at high fidelity):
   create_image("add logo to woman's shirt", input_images=["woman.jpg", "logo.png"])

5. Masked inpainting:
   create_image("add flamingo", input_images=["pool.png"], mask_filename="pool_mask.png")

6. Fast draft:
   create_image("quick sketch of a cat", tool_config={"type": "image_generation", "quality": "low"})

7. Iterative refinement:
   resp1 = create_image("a cyberpunk character")
   resp2 = create_image("add neon details", previous_response_id=resp1.id)

8. Force a fresh image even with a prior response in context:
   create_image("a new cat", previous_response_id=prev.id,
                tool_config={"type": "image_generation", "action": "generate"})

Returns ImageResponse with: id, status, created_at (and filename, when you gave one)"""
)

GET_IMAGE_STATUS = """Check the status of one create_image job.

A one-off check. To wait for completion, use wait_for([response_id, ...], download=true)
instead of calling this repeatedly — it waits for several ids at once and saves the images.

Returns ImageResponse with: id, status, created_at"""

DOWNLOAD_IMAGE = """Download a completed generated image to reference path.

IMPORTANT: Only for a completed job. Usually unnecessary: wait_for(..., download=true)
already saves the image. Use this for a custom filename or a job finished earlier.

The image is saved to IMAGE_PATH and can immediately be used with create_video.

Parameters:
- response_id: The response ID from create_image (required)
- filename: Custom filename (optional; defaults to the one given to create_image, else auto-generated)

Returns ImageDownloadResult with: filename, size, format"""


# ==================== IMAGES API TOOL DESCRIPTIONS ====================

GENERATE_IMAGE = (
    """RECOMMENDED default image tool. SYNCHRONOUS (Images API): one call returns the finished image.

Blocks until the image is ready and saves it to disk in one step. Provides token usage for
cost tracking.

**generate_image vs create_image:** this one is synchronous and the default for any single
image. create_image starts a background job instead: use it for several images at once
(start them all, then one wait_for call collects them) or for iterative refinement chains
(previous_response_id). To edit an existing image, use edit_image.

Parameters:
- prompt: Text description of the image (required, max 32k chars)
- model: Image model to use. Default: "gpt-image-2.6-flare". See model summary below.
- size: Image dimensions. Default: "auto". See size guidance below.
- quality: Generation quality. Default: "auto"
  * "auto", "low", "medium", "high" on every GPT image model
  * "xhigh", "max" on gpt-image-2.6 and 2.5 only (raises on other models)
- background: Background type. Default: "auto"
  * "auto", "transparent", "opaque"
  * NOTE: gpt-image-2 does NOT support transparent (raises); gpt-image-2.6 and 2.5
    do, with png or webp output
- output_format: Output format. Default: "png"
  * "png", "jpeg", "webp"
- moderation: Content moderation. Default: "auto"
  * "auto", "low"
- filename: Custom output filename (optional)

"""
    + _IMAGE_MODELS_SUMMARY
    + "\n\n"
    + _IMAGE_SIZE_GUIDANCE
    + """

Returns ImageGenerateResult with: filename, size, format, model, usage

Example workflows:

1. Basic generation (gpt-image-2.6-flare):
   generate_image("a sunset over mountains")

2. Maximum quality 2K landscape:
   generate_image("mountain vista at golden hour", size="2560x1440", quality="max")

3. Transparent background (supported by the default model):
   generate_image("product icon", background="transparent", output_format="png")

4. Fast draft:
   generate_image("quick sketch", quality="low")"""
)

EDIT_IMAGE = (
    """Edit images using OpenAI's Images API with gpt-image-2.6-sunburst (default).

Modify existing images based on a prompt. Supports up to 16 input images.
Returns immediately with the edited image (no polling required).

Parameters:
- prompt: Text description of desired edits (required, max 32k chars)
- input_images: List of image filenames from IMAGE_PATH (required, max 16 images)
- model: Image model. Default: "gpt-image-2.6-sunburst" (detail and consistency across edits). See model summary below.
- mask_filename: PNG mask with alpha channel for inpainting (optional)
  * Transparent areas = edit these regions
  * Opaque areas = preserve original
- size: Output dimensions. Default: "auto". See size guidance below.
- quality: Generation quality. Default: "auto"; "xhigh"/"max" on gpt-image-2.6 and 2.5 only
- background: Background type. Default: "auto" (transparent unsupported on gpt-image-2)
- output_format: Output format. Default: "png"
- input_fidelity: No effect on any current model. gpt-image-2, 2.5 and 2.6 always
  process inputs at high fidelity and the API rejects the flag, so it is stripped.
  Accepted only so existing calls keep working.
- filename: Custom output filename (optional)

"""
    + _IMAGE_MODELS_SUMMARY
    + "\n\n"
    + _IMAGE_SIZE_GUIDANCE
    + """

Returns ImageGenerateResult with: filename, size, format, model, usage

Example workflows:

1. Simple edit (gpt-image-2.6-sunburst):
   edit_image("add a hat", input_images=["person.png"])

2. Multi-image composition:
   edit_image("combine into collage", input_images=["photo1.jpg", "photo2.jpg", "photo3.jpg"])

3. Inpainting with mask:
   edit_image("add flamingo", input_images=["pool.png"], mask_filename="pool_mask.png")

4. Face-preserving edit (inputs are always high fidelity):
   edit_image("change hair color to red", input_images=["portrait.jpg"])"""
)


# ==================== AUDIO TOOL DESCRIPTIONS ====================

LIST_AUDIO_FILES = """List, filter, and sort audio files with comprehensive filtering options.

Use this to discover available audio files for transcription, chat, or TTS workflows.
Supports advanced filtering by metadata, pattern matching, and flexible sorting.

Supported formats:
- Transcription (Whisper/GPT-4o): flac, mp3, mp4, mpeg, mpga, m4a, ogg, wav, webm
- Chat (GPT-4o audio): mp3, wav

Parameters:
- pattern: Optional case-insensitive filter — a substring, or a glob like "*.mp3" when it contains * ? or [.
  NOT a regex: ^ $ | ( ) + and backslash are rejected with an error (use ? for one arbitrary character;
  match a literal [ as [[])
- min_size_bytes: Minimum file size in bytes (optional)
- max_size_bytes: Maximum file size in bytes (useful for API limits like 25MB)
- min_duration_seconds: Minimum audio duration in seconds (optional)
- max_duration_seconds: Maximum audio duration in seconds (optional)
- min_modified_time: Minimum file modification time as Unix timestamp (optional)
- max_modified_time: Maximum file modification time as Unix timestamp (optional)
- format: Filter by specific audio format (e.g., 'mp3', 'wav') (optional)
- sort_by: Sort by 'name', 'size', 'duration', 'modified_time', or 'format'. Default: 'name'
- reverse: Set to true for descending order, false for ascending. Default: false

Returns list of FilePathSupportParams with full metadata:
- file_name: Name of the file
- size_bytes: File size in bytes
- format: Audio format (mp3, wav, etc.)
- duration_seconds: Audio duration (if available)
- modified_time: Last modified timestamp
- transcription_support: List of supported transcription models (if applicable)
- chat_support: List of supported chat models (if applicable)

Example workflows:
1. Find all mp3 files: list_audio_files(format="mp3")
2. Find large files needing compression: list_audio_files(min_size_bytes=26214400)
3. Find recent recordings: list_audio_files(sort_by="modified_time", reverse=true, limit=10)
4. Find meetings: list_audio_files(pattern="meeting.*")"""

GET_LATEST_AUDIO = """Get the most recently modified audio file with model support info.

Quick way to access the latest audio recording without filtering.
Returns full metadata including supported models for transcription and chat.

Returns FilePathSupportParams with metadata for the latest audio file.

Example workflow:
1. get_latest_audio() -> latest file metadata
2. transcribe_audio(file_name=metadata.file_name)"""

CONVERT_AUDIO = """Convert audio files to GPT-4o compatible formats (mp3 or wav).

Use this when you have audio in unsupported formats (like flac, m4a, ogg) and need
to convert for GPT-4o audio chat, which only supports mp3 and wav.

Whisper transcription supports many formats, but GPT-4o audio chat is more limited.
This tool ensures compatibility.

Parameters:
- input_file_name: Name of the input audio file to convert (required)
- target_format: Target format - "mp3" (smaller, lossy) or "wav" (larger, lossless). Default: "mp3"
- output_filename: Optional custom name for output file (defaults to input name with new extension).
  Must carry an audio extension (mp3, wav, flac, m4a, ogg, ...) — this tool cannot mint a .json or .html.

The input must be a self-contained audio container (mp3, wav, flac, aac, ogg/oga/opus, m4a/m4b/mp4/mov,
aiff/aif/aifc, wma, mka/webm, amr, au, caf, mpeg/mpga). Playlist formats (hls, m3u8, concat, dash) are refused.

Returns AudioProcessingResult with:
- output_file: Name of the converted file

Example workflow:
1. list_audio_files(format="flac") -> find "recording.flac"
2. convert_audio("recording.flac", target_format="mp3") -> "recording.mp3"
3. chat_with_audio("recording.mp3")"""

COMPRESS_AUDIO = """Compress audio files that exceed API size limits.

OpenAI APIs have a 25MB file size limit. Use this tool to automatically compress
large audio files by adjusting bitrate while maintaining acceptable quality.

ONLY USE THIS IF:
- User explicitly requests compression
- Other tools fail with "file too large" errors
- File size exceeds 25MB (26,214,400 bytes)

The tool compresses only if necessary. A file already under the limit is left
as-is — but if you named an output_filename, you still get that file: it is
copied rather than re-encoded, so the input is never consumed.

Parameters:
- input_file_name: Name of the input audio file to compress (required)
- max_mb: Maximum target size in MB. Default: 25 (API limit)
- output_filename: Optional custom name for compressed file (defaults to input name with _compressed suffix).
  Must carry an audio extension; the same input-container rule as convert_audio applies.

Returns AudioProcessingResult with:
- output_file: Name of the file that now exists — output_filename when you gave one,
  the input's own name otherwise

Example workflow:
1. list_audio_files(min_size_bytes=26214400) -> find large files
2. compress_audio("huge_recording.wav", max_mb=25) -> "huge_recording_compressed.wav"
3. transcribe_audio("huge_recording_compressed.wav")"""

TRANSCRIBE_AUDIO = """Transcribe audio using OpenAI's transcription models.

Standard transcription tool for converting speech to text with high accuracy.
Supports multiple models, response formats, and advanced features like timestamps.

Model recommendations:
- gpt-transcribe: RECOMMENDED - OpenAI's current transcription model (DEFAULT)
- gpt-4o-transcribe / gpt-4o-mini-transcribe: older GPT-4o models, shut down 2027-02-26
- whisper-1: shuts down 2027-02-26; until then the only model with word or segment timestamps
  and srt / vtt / verbose_json output. After that date OpenAI offers none of these; word
  timings come only from ElevenLabs scribe_v2 (`sanzaru audio transcribe --model scribe_v2`).

Supported formats: flac, mp3, mp4, mpeg, mpga, m4a, ogg, wav, webm

LONG FILES ARE HANDLED FOR YOU. Over ~8 minutes the file is split into overlapping
90-second windows, transcribed in parallel, and stitched — because a single request
truncates long audio SILENTLY (a 13-minute file returned cut off at ~10.5 minutes with
no error) and fails outright around 30 minutes. Do not pre-cut long audio yourself.
The result sets `chunked: true` and lists each window's offsets and text, so you can
check coverage rather than trust it.

Parameters:
- input_file_name: Name of the audio file to transcribe (required)
- model: Transcription model. Default: "gpt-transcribe"
- response_format: Output format. Default: "text"
  * "text": Plain text transcription
  * "json": JSON with text
  * "verbose_json": JSON with text, language, duration, timestamps (whisper-1 only)
  * "srt": SubRip subtitle format (whisper-1 only)
  * "vtt": WebVTT subtitle format (whisper-1 only)
  The last three end when whisper-1 shuts down on 2027-02-26.
- prompt: Optional hint to guide transcription (speaker names, context, jargon, etc.)
- timestamp_granularities: Optional list - ["word"] for word-level, ["segment"] for sentence-level, or both

Returns TranscriptionResult with:
- text: Transcribed text
- format: Response format used
- model: Model used
- duration_seconds: Audio duration (if available)

Example workflows:
1. Basic transcription:
   transcribe_audio("meeting.mp3")

2. With speaker context:
   transcribe_audio("interview.wav", prompt="Speakers: Alice (interviewer), Bob (CEO)")

3. Generate subtitles (whisper-1, until 2027-02-26):
   transcribe_audio("video.mp3", model="whisper-1", response_format="srt")

4. Word-level timestamps (whisper-1, until 2027-02-26):
   transcribe_audio("speech.wav", model="whisper-1", response_format="verbose_json",
                    timestamp_granularities=["word"])"""

CHAT_WITH_AUDIO = """Interactive audio analysis using OpenAI's audio understanding models.

Have a conversation about audio content. Unlike transcription which just converts
speech to text, this tool lets you ask questions, analyze tone, extract insights,
summarize, or discuss the audio content.

Supported formats: mp3, wav only (use convert_audio for other formats)

Model recommendations:
- gpt-audio-1.5: RECOMMENDED - Best audio understanding (DEFAULT)
- gpt-audio, gpt-audio-mini and their dated snapshots: older models, shut down 2027-01-20

Parameters:
- input_file_name: Name of the audio file to analyze (required)
- model: Audio chat model. Default: "gpt-audio-1.5"
- system_prompt: Optional system context (e.g., "You are analyzing a medical interview")
- user_prompt: Question or instruction (e.g., "What are the main topics discussed?"). Always ask
  something specific; when omitted, the tool asks for a description of the recording.
  gpt-audio-1.5 often wraps its answer in a JSON object whatever you ask — read the values.

Returns ChatResult with:
- response_text: The model's analysis or response
- model: Model used

Example workflows:
1. Summarize audio:
   chat_with_audio("lecture.mp3", user_prompt="Summarize the main points in 3 bullet points")

2. Analyze tone:
   chat_with_audio("call.wav", user_prompt="Analyze the emotional tone and sentiment")

3. Extract information:
   chat_with_audio("interview.mp3", user_prompt="List all action items mentioned")

4. Question answering:
   chat_with_audio("meeting.wav", user_prompt="What decisions were made about the product launch?")"""

TRANSCRIBE_WITH_ENHANCEMENT = """Enhanced transcription with specialized AI-powered templates.

Provides transcription with additional AI enhancements beyond basic speech-to-text.
Uses specialized prompts to add context, analysis, or formatting to the transcription.

Enhancement types:
- detailed: Includes tone, emotion, background sounds, pauses, emphasis
  Example: "Said with frustration. [Background: traffic noise]. Long pause."

- storytelling: Transforms transcript into narrative form with descriptive language
  Example: "The speaker passionately described..."

- professional: Formal, business-appropriate formatting with proper grammar
  Example: Converts casual speech to polished business writing

- analytical: Adds analysis of speech patterns, key points, structure, themes
  Example: Includes notes like "[Key Point]", "[Repetition for emphasis]"

Parameters:
- input_file_name: Name of the audio file to transcribe (required)
- enhancement_type: Type of enhancement. Default: "detailed"
- model: Transcription model. Default: "gpt-transcribe"
- response_format: Output format. Default: "text"
- timestamp_granularities: Optional timestamp granularities (optional)

Returns TranscriptionResult with enhanced transcription.

Example workflows:
1. Detailed meeting notes:
   transcribe_with_enhancement("meeting.mp3", enhancement_type="detailed")

2. Convert presentation to narrative:
   transcribe_with_enhancement("talk.wav", enhancement_type="storytelling")

3. Professional documentation:
   transcribe_with_enhancement("interview.mp3", enhancement_type="professional")

4. Speech analysis:
   transcribe_with_enhancement("speech.wav", enhancement_type="analytical")"""

CREATE_AUDIO = """Generate text-to-speech audio using OpenAI or ElevenLabs.

Convert text to natural-sounding speech with multiple voice options and customization.
Handles texts of any length by automatically splitting into chunks at natural boundaries
and concatenating the audio seamlessly (the per-request limit is provider-specific).

Providers:
- openai (DEFAULT): named voices, `instructions` style control, speed 0.25-1.5. Read aloud by
  gpt-realtime-2.1-mini on the Realtime API (OpenAI shuts down its speech-endpoint models,
  gpt-4o-mini-tts and tts-1, on 2027-01-06)
- elevenlabs: voice library + `voice_settings` tuning, speed 0.7-1.2, needs ELEVENLABS_API_KEY
  and the [elevenlabs] extra

Model recommendation:
- gpt-realtime-2.1-mini: RECOMMENDED for openai (DEFAULT) - about $0.025 per minute of audio
- gpt-realtime-2.1: the larger Realtime model, several times the price
- gpt-4o-mini-tts / tts-1 / tts-1-hd: retired; still accepted and mapped to gpt-realtime-2.1-mini
- eleven_v4: RECOMMENDED for elevenlabs (DEFAULT) - most expressive, 90+ languages, inline
  audio tags that can be stacked ("[whispers] [nervously] ..."); ignores speed, so any speed
  other than 1.0 is refused
- eleven_v4_turbo: near-v4 quality at half the character cost and lower latency;
  good for drafts. Also ignores speed
- eleven_v3: previous generation; ignores speed
- eleven_multilingual_v2: use when you need ElevenLabs speed control (0.7-1.2)
- eleven_flash_v2_5 / eleven_turbo_v2_5: lowest latency and cost

Available voices (OpenAI — each with distinct characteristics):
- marin, cedar: OpenAI's recommendation for best quality
- alloy: Neutral, balanced (the default)
- ash: Authoritative, confident
- ballad: Warm, expressive
- coral: Bright, energetic
- echo: Deep, resonant
- sage: Calm, soothing
- shimmer: Smooth, polished
- verse: Versatile, expressive
fable, nova and onyx were speech-endpoint voices the Realtime API does not serve; they are
still accepted and map to ballad, marin and cedar.

ElevenLabs voices are opaque voice ids from your own voice library (e.g. "21m00Tcm4TlvDq8ikWAM"),
not names from the list above.

Parameters:
- text_prompt: Text to convert to speech (required, any length)
- model: TTS model. Default: "gpt-realtime-2.1-mini" (openai) / "eleven_v4" (elevenlabs)
- voice: OpenAI voice name, or an ElevenLabs voice id. Default: "alloy" (openai); elevenlabs has
  no default and requires an explicit voice id
- instructions: Optional style guidance (e.g., "Speak slowly and clearly", "Use British accent", "Sound excited").
  OPENAI ONLY — ElevenLabs ignores it. For expressive ElevenLabs delivery, put inline audio tags
  in the text itself with eleven_v4: "[whispers] this is the secret. [laughs] Got you."
- speed: Speech speed. openai: 0.25 (very slow) to 1.5 (fast). elevenlabs: 0.7-1.2, and
  the v3/v4 models reject any value other than 1.0 (the API would accept it and read at normal
  pace). Default: 1.0
- output_filename: Optional custom filename (defaults to "speech_<timestamp>.mp3"). Must carry an audio
  extension (mp3, wav, flac, m4a, ogg, ...); this tool cannot mint a .json or .html
- provider: "openai" (default) or "elevenlabs"
- voice_settings: ELEVENLABS ONLY. Object with any of: stability (0-1), similarity_boost (0-1),
  style (0-1), use_speaker_boost (bool), speed (0.7-1.2, overrides the `speed` param).
  Rejected when provider is "openai".

Returns TTSResult with:
- output_file: Name of the generated audio file (use this exact filename in follow-up calls like view_media)
- warnings: Empty when all is well. Otherwise tell the user: the audio may not match the text (long
  passages that repeat themselves, such as contracts, are the usual cause)

Example workflows:
1. Basic TTS:
   create_audio("Hello, welcome to our service!")

2. Custom voice and style:
   create_audio("Important announcement", voice="cedar", instructions="Speak slowly and authoritatively")

3. Fast narration:
   create_audio("Quick update", voice="marin", speed=1.3)

4. Long-form content:
   create_audio("An entire blog post with thousands of words...")  # Automatically chunks

5. Custom filename:
   create_audio("Welcome message", voice="shimmer", output_filename="welcome.mp3")

6. ElevenLabs with voice tuning:
   create_audio("[excited] You are not going to believe this.",
                provider="elevenlabs", voice="21m00Tcm4TlvDq8ikWAM",
                voice_settings={"stability": 0.4, "similarity_boost": 0.85})"""


# ==================== PODCAST GENERATION TOOL DESCRIPTIONS ====================

GENERATE_PODCAST = """Generate a multi-voice podcast from a structured PodcastScript. THE recommended way to
make a podcast — from a script, or from just a topic.

Given only a topic, write the script yourself (hosts, turns, inline audio tags; ~150 words
per minute of audio) and render it here. Prefer this over `simulate_podcast`, which is
experimental: unscripted, far more expensive, and variable from run to run.

Takes a fully-specified script with speaker definitions and segment content, generates
every segment via TTS in parallel (bounded per provider), and stitches them into a single
audio file with configurable silence gaps and optional loudness normalization.

Speakers choose their provider independently, so one episode can mix OpenAI and ElevenLabs
voices. Provider precedence: speaker.provider > config.provider > the `provider` argument.

**Recommended engine — prefer ElevenLabs whenever it is configured:**
ElevenLabs speakers on eleven_v4 (the ElevenLabs default), config.render_mode "dialogue",
and verify=true. The model paces the exchange and performs inline audio tags — stacked
ones too ("[laughs] [defensive] Oh, we checked.") — and verify confirms every line is
actually in the audio. Use eleven_v4_turbo (per-speaker "model") for drafts: half the
character cost, roughly half the render time. Stay on "segments" when you need exact gaps,
per-speaker voice_settings, or cheap single-line retries (see Render modes below).
OpenAI (the default provider) needs no extra key or extra, so use it when ElevenLabs is
not configured — OpenAI speakers never batch, so render_mode does not change them.

All state is in-memory — no temp files are created. The final output is written directly
to the audio storage path.

**Schema:**

script must be a JSON object matching this structure:

Only "speakers" and "segments" are required; every other field below defaults.
The smallest script that renders is:

  {"speakers": [{"name": "Alex", "voice": "ash"}],
   "segments": [{"speaker": "Alex", "text": "Hello."}]}

A script that fails validation reports EVERY problem at once, so fixing it takes
one edit cycle rather than one per field.

{
  "title": string,                   // Names the default output file (optional;
                                     // defaults to "podcast" — the generated
                                     // filename appends its own timestamp)
  "description": string,             // Optional show notes (optional)
  "speakers": [                      // 1-4 speaker definitions (required)
    {
      "name": string,                // Display name, e.g. "Alex" (required)
      "voice": string,               // openai: marin|cedar|alloy|ash|ballad|coral|echo|sage|shimmer|verse
                                     // elevenlabs: a voice id from your library (required, no default)
      "id": string,                  // Referenced in segments (optional; defaults to "name", so
                                     // segments may just say the name). Must be unique.
      "speed": number,               // Optional, default 1.0. openai 0.25-1.5; elevenlabs 0.7-1.2;
                                     // the v3/v4 models reject any value but 1.0 — omit it there
      "instructions": string,        // Style directives (e.g. "Speak confidently and clearly").
                                     // Optional, and OPENAI ONLY — ignored by elevenlabs speakers;
                                     // use inline audio tags like [whispers] in segment text with
                                     // eleven_v4, and omit this field entirely
      "role": string,                // Optional: "host"|"cohost"|"narrator"|"interviewer"|"guest"
      "provider": string,            // Optional: "openai" (default) | "elevenlabs"
      "model": string,               // Optional per-speaker model override; must belong to the
                                     // speaker's provider
      "voice_settings": {            // Optional, ELEVENLABS ONLY
        "stability": number,         //   0-1
        "similarity_boost": number,  //   0-1
        "style": number,             //   0-1
        "use_speaker_boost": boolean,
        "speed": number              //   0.7-1.2, overrides "speed" above
      }
    }
  ],
  "segments": [                      // Ordered list of spoken segments (required, max 2000)
    {
      "speaker": string,             // Must match a speaker id (required)
      "text": string,                // Spoken content (required, max 40000 chars)
      "pause_after": number,         // Silence in ms after this segment (optional, 0-60000;
                                     // overrides default_pause_ms; null = not set)
      "speed_override": number,      // Override speaker speed for this segment (optional; also
                                     // wins over the speaker's voice_settings "speed")
      "instruction_override": string // Override speaker instructions for this segment (optional)
    }
  ],
  "config": {                        // Global podcast settings (optional — omit for all defaults)
    "default_pause_ms": number,      // Default silence between segments (optional, 0-60000, default 600)
    "intro_silence_ms": number,      // Silence before first segment (optional, 0-60000; 500ms recommended)
    "outro_silence_ms": number,      // Silence after last segment (optional, 0-60000; 1000ms recommended)
                                     // All silence in the episode together may not exceed one hour
                                     // (summed as if every segment's pause were inserted).
    "normalize_loudness": boolean,   // Peak-normalize each segment for volume (optional, default true)
    "output_format": "mp3"|"wav",    // Output format (optional, default "mp3")
    "output_bitrate": string,        // MP3 bitrate (optional; default "192k")
    "provider": string,              // Optional episode default: "openai" | "elevenlabs"
    "max_concurrency": number,       // Optional cap on parallel TTS requests (positive int;
                                     // default: the provider's own cap - 8 Realtime sessions for
                                     // OpenAI - else 32). ElevenLabs enforces a per-tier
                                     // cap (2-15, or 4-30 on Flash/Turbo v2.5 — v4 Turbo is in
                                     // the standard pool); lower this if you see HTTP 429.
    "render_mode": string,           // Optional: "segments" (default) | "dialogue"
    "dialogue_stability": number     // Optional 0-1, dialogue mode only
  }
}

**Render modes:**
- "segments" (default): one TTS request per segment, joined with your configured
  silence gaps. Full control; every segment is independent, so a single bad
  render can be retried on its own.
- "dialogue": consecutive turns that share a dialogue-capable provider and model
  (ElevenLabs eleven_v4, eleven_v4_turbo, eleven_v3) are sent as ONE request, so the model paces
  the conversation itself — turn-taking, reactions landing on the previous line.
  Noticeably more natural. Turns that cannot join a run still render per segment,
  so mixed episodes keep working: OpenAI speakers, other models, a lone turn, a
  stretch in one voice (no turn-taking to pace), a turn that alone fills the
  2000-character request budget.

  Inside a dialogue run: `pause_after` is ignored (the model owns the pacing) and
  per-speaker `voice_settings`/`speed` do not apply — the endpoint takes a single
  `config.dialogue_stability` for the whole request. Runs are split at turn
  boundaries to stay under 2000 characters per request.

**Choosing a mode — dialogue buys pacing and sells partial retry:**
A run is ONE request, so it is all-or-nothing: one bad line cannot be re-rendered
alone, and fixing it re-spends every character in the batch. That bites on
ElevenLabs, where quota is drawn down per character submitted and inline audio
tags — the only *per-turn* direction inside a run — count too.

The budget is per request, summed across consecutive turns, so where a run splits
decides what gets batched: a turn left single-voice after a split renders as an
ordinary segment instead (regaining pause_after and per-speaker tuning, losing
the model-paced turn-taking). Nothing fails and nothing costs extra — you simply
do not get dialogue for that turn, and it can happen with every turn well under
the ceiling, so plan the running total rather than each turn in isolation.
(A CLI caller can read the shortfall off the render log; over MCP there is no
stderr channel, so the batching counts are not observable from here.)

Choose "segments" for exact gaps, per-speaker tuning, cheap retry, or a tight
character budget; "dialogue" for natural conversation on a script you are
confident in.

**Voice guide (OpenAI):**
- marin, cedar: OpenAI's best-quality voices — good for hosts
- ash: Authoritative, confident — good for hosts and anchors
- alloy: Neutral, balanced — good all-rounder
- coral: Bright, energetic — good for enthusiastic co-hosts
- ballad: Warm, expressive — good for narrative segments
- shimmer: Smooth, polished — good for intros and sign-offs
(fable, nova and onyx are retired; they still work and map to ballad, marin and cedar.)

**Recommended voice pairings:**
- News/analysis: marin (host) + ash (co-host)
- Technical deep-dive: cedar (host) + coral (co-host)
- Narrative/documentary: ballad (narrator) + alloy (interview subject)
- Debate: ash (moderator) + shimmer (guest A) + marin (guest B)

**ElevenLabs premade voices** (ids are the same on every account):
- George JBFqnCBsd6RMkjVDRZzb: warm British storyteller — hosts, narrators
- Alice Xb7hH8MSUJpSbSDYk0k2: clear British educator — hosts, explainers
- Laura FGY2WhTYpPnrIDTdsKH5: quirky, enthusiastic — co-hosts
- Roger CwhRBWXzGAHq8TQ4Fs17: laid-back, dry — co-hosts, skeptics
- Matilda XrExE9yKIg1WjnnlVkGX: knowledgeable, professional — experts, guests
Pairings that dogfooded well on eleven_v4: George + Laura; Alice + Roger + Matilda.

**Duration estimation:**
Before running, estimate duration: ~150 words/minute at 1.0x speed.
A 10-minute podcast needs ~1500 words of content.

**Parameters:**
- script: PodcastScript object (required)
- model: Default model for OpenAI speakers. Default: "gpt-realtime-2.1-mini". ElevenLabs speakers
  fall back to "eleven_v4" unless they set their own "model".
- provider: Episode-wide default provider, overridden by config.provider and speaker.provider.
  Default: "openai"
- output_filename: Optional name to write the episode under (defaults to a title-and-timestamp
  slug). A bare filename with an audio extension (mp3, wav, m4a, flac, ogg, ...): paths are
  rejected, so are non-audio extensions, a simulated run's bookkeeping name (`simrun_<id>.json`)
  and the audio of a recorded act (one with a `.json` act sidecar beside it) — all before any
  synthesis is paid for.
- verify: Default false. Transcribe each rendered unit and check it actually says what the
  script said, re-rendering the ones that do not, once. TTS drops segment tails and whole short
  segments at random with no error, and `transcript` is only an echo of the input, so it is no
  evidence. Costs one transcription per unit.

**Returns** PodcastResult with:
- output_file: The name actually written — always the file that exists, whether it came from
  output_filename or the default (use with view_media or list_audio_files)
- title: Podcast title
- segment_count: Number of segments generated
- estimated_duration_seconds: Estimated total duration
- speakers: List of speaker display names
- transcript: Full formatted transcript (an echo of the script, not evidence of the audio)
- usage: Characters and requests per provider/model
- verified: null unless `verify` was requested; true only when every segment was transcribed AND
  found in the audio; false when any segment was missing OR could not be checked at all. Read
  `segment_verdicts` to tell the two apart — the episode is written either way.
- verify_retries: Segments re-rendered because verification flagged them
- warnings: Segments whose reading never matched the script or could not be checked. Tell the user
- segment_verdicts: Per segment: `ok` (no problem found), `checked` (actually transcribed and
  compared), `reason` (`tail_missing` | `segment_missing` | `diverged`, or `not_transcribed` |
  `too_large_to_verify` when `checked` is false), `similarity`, `retried`

**Example (minimal two-speaker podcast):**
{
  "title": "tech_talk_ep1",
  "speakers": [
    {"id": "host", "name": "Alex", "voice": "ash", "speed": 1.0, "instructions": "Confident host"},
    {"id": "cohost", "name": "Sam", "voice": "marin", "speed": 1.05, "instructions": "Curious co-host"}
  ],
  "segments": [
    {"speaker": "host", "text": "Welcome to Tech Talk. Today we are discussing functional programming."},
    {"speaker": "cohost", "text": "I am really excited about this one. Haskell in production — is it real?", "pause_after": 1000},
    {"speaker": "host", "text": "It absolutely is. Let us break down why."}
  ],
  "config": {
    "default_pause_ms": 600,
    "intro_silence_ms": 500,
    "outro_silence_ms": 1000,
    "normalize_loudness": true,
    "output_format": "mp3",
    "output_bitrate": "192k"
  }
}

**Example (mixed-provider episode):**
{
  "title": "mixed_ep1",
  "speakers": [
    {"id": "host", "name": "Alex", "voice": "ash", "instructions": "Confident host"},
    {"name": "Sam", "voice": "21m00Tcm4TlvDq8ikWAM", "provider": "elevenlabs",
     "voice_settings": {"stability": 0.45, "similarity_boost": 0.85}}
  ],
  "segments": [
    {"speaker": "host", "text": "Welcome back. Today we have a special guest."},
    {"speaker": "Sam", "text": "[warmly] Thanks for having me. I have been looking forward to this."}
  ],
  "config": {
    "default_pause_ms": 600,
    "normalize_loudness": true,
    "output_format": "mp3",
    "max_concurrency": 3
  }
}"""


SIMULATE_PODCAST = """EXPERIMENTAL. Record a podcast by having N realtime voice agents actually talk to each other.

For a podcast, use `generate_podcast` first — even when you only have a topic: write the
script yourself, then render it with ElevenLabs speakers on eleven_v4, render_mode
"dialogue" and verify=true. That is the recommended path: cheaper, faster, predictable,
and verified line by line. Use this tool only when the user explicitly asks for an
unscripted, generated conversation (or asks for simulate_podcast by name).

Nothing here is scripted. Each host is a `gpt-realtime` session with a persona; a producer
gives one host the floor at a time and plays that audio into the other hosts' ears, so they
respond to what was actually said, including delivery and timing. The conversation is an
OUTPUT of this tool, not an input — the transcript is saved beside the episode.

**Which podcast tool to use:**
- `generate_podcast` with ElevenLabs + render_mode="dialogue" + verify — RECOMMENDED for
  any podcast, topic or script. Given a topic, write the script, then render it: eleven_v4
  paces the turns itself, performs inline audio tags, and verify confirms every line.
- `generate_podcast` with render_mode="segments" — a script that needs exact gaps,
  per-speaker settings, or per-segment retry.
- `simulate_podcast` (this one, experimental) — only when the user wants the conversation
  itself to be generated, unscripted. Hosts can genuinely disagree and react, but content
  and pacing vary run to run, it is the most expensive tool here, and there is no script
  to check the audio against.

**COST WARNING.** This is the most expensive tool in sanzaru. A 12-minute episode runs
roughly $0.40 on gpt-realtime-2.1-mini and ~$3 on gpt-realtime-2.1. ALWAYS call once with
`dry_run: true` first — it plans the episode and projects turns, duration, tokens and
dollars without recording anything or spending audio tokens. **Pass the `rundown` it returns
to the real call.** A `premise` is planned afresh each time, so without it you record a
different episode than the one you priced. The projection is an estimate (one measured
run came in 27% over it), so leave room in the cap. Set `max_cost_usd` on the real
call. Prefer `model: "gpt-realtime-2.1-mini"` unless the user asked for maximum quality.

**Two ways in:**
1. `premise` — a sentence about the topic. Pre-production plans the acts and invents hosts.
2. `rundown` — a full plan (see below), typically produced by a `dry_run` call or by
   `sanzaru podcast rundown`, then hand-edited.

**How an episode is recorded.** The episode is split into acts, each recorded in its own
sessions, in parallel. This is not an optimization: a Realtime WebSocket closes at 60
minutes, so a long episode cannot be one session. It also keeps cost linear and puts a
30-minute episode at 1-2 minutes of wall clock.

Because acts record in parallel, an act CANNOT hear another act. Coherence comes entirely
from what the rundown says: `prior_context` (what earlier acts covered), `upcoming` (what
later acts own, filled in automatically), and `handoff` (where to leave off).

**Schema (all fields optional unless noted):**

{
  "premise": string,               // Topic to plan from. Required unless `rundown` is given.
  "rundown": {                     // A full plan; skips pre-production
    "title": string,
    "premise": string,
    "style": string,               // One line of tone/format direction
    "hosts": [
      {"id": string, "name": string,
       "voice": string,            // realtime voice: marin|cedar|alloy|ash|ballad|coral|
                                   // echo|sage|shimmer|verse (NOT a TTS or ElevenLabs voice)
       "persona": string,          // 2-3 sentences, second person ("You are ...")
       "model": string}            // Optional per-host model override
    ],
    "acts": [
      {"id": string, "title": string, "topic": string,
       "talking_points": [string], // 3-4 concrete claims/examples, one sentence each
       "target_seconds": number,   // Soft duration budget for the act
       "max_turns": number,        // Planned turn budget; roughly target_seconds/turn_seconds + 1.
                                   // NOT a hard cap: an act extends up to 1.5x this to reach
                                   // target_seconds when turns run short (max_turns=1 never
                                   // extends). Cost tracks target_seconds, so the extension
                                   // barely moves it — and dry_run already projects against
                                   // the extended ceiling, so budget from its number as-is.
                                   // DO expect acts to reach target_seconds, where they used
                                   // to fall short. Talking points are scheduled across the
                                   // extended range too, so a list slightly longer than the
                                   // planned turns still gets covered.
       "prior_context": string,    // What earlier acts covered. Empty for act 1.
       "upcoming": string,         // What later acts own. Derived when empty.
       "handoff": string,          // Where to leave the conversation. Empty for the last act.

       // --- direct it yourself (all optional; see "You are the producer" below)
       "direction": string,        // How to play this act, in your own words
       "turn_notes": {"0": string},// Producer note per turn index, replacing the default.
                                   // "" suppresses the note for that turn entirely.
                                   // Setting this without speaking_order pins the act to open
                                   // on the FIRST listed host, so the indexes stay meaningful.
       "closing_note": string,     // The note for whichever turn lands the act. Use this to
                                   // direct the close AND keep max_turns-1 an ordinary turn.
       "speaking_order": [string]} // Host ids per turn, cycled. Default: round-robin, rotated
                                   // per act (unless turn_notes pins it, above).
    ]
  },
  "title": string, "style": string,
  "hosts": [HostSpec],             // Fix the cast when planning from a premise
  "acts": number,                  // Act count when planning from a premise (default 4)
  "target_minutes": number,        // Episode length (default 12)

  "model": string,                 // Realtime model (default "gpt-realtime-2.1"). "gpt-live-1.1" is
                                   // EXPERIMENTAL: full-duplex Live API billed $0.05 per
                                   // session-minute PER HOST (no tokens); floor control is
                                   // advisory and turn ends are inferred from silence.
  "planner_model": string,         // Text model for pre-production (default "gpt-6.2-sol")
  "turn_seconds": number,          // Target upper bound per turn (default 15)
  "turn_tokens": number,           // Hard per-turn output cap; 0 = derive from turn_seconds
  "live_mode": "duplex"|"cued",    // gpt-live-* only. duplex (default): hosts hear each other
                                   // continuously and take turns themselves; the producer steers
                                   // with silent notes and the act is a live mix (acts run in real
                                   // time). cued: one host cued at a time, the Realtime loop.

  "max_cost_usd": number,          // Abort once spend crosses this. STRONGLY RECOMMENDED.
  "max_concurrent_sessions": number, // Realtime sessions across all acts (default 6)

  "dry_run": boolean,              // Plan and project only. Records nothing. START HERE.
  "run_id": string,                // Name the run so resume is predictable (the minted id is
                                   // printed on stderr only). Recording twice under one id is
                                   // refused, not merged — resume it or pick another. Planning
                                   // (dry_run) against an existing id is always fine.
  "resume": boolean,               // Reuse checkpointed acts, record only what is missing
  "stems": boolean,                // Also write one time-aligned track per host
  "qc": boolean,                   // Verify the result (default true)
  "qc_retry": boolean,             // Re-record acts QC flags, once

  "output_format": "mp3"|"wav", "output_bitrate": string, "filename": string,
  "act_gap_ms": number,            // Silence between acts (default 700)
  "intro_silence_ms": number, "outro_silence_ms": number,
  "normalize_loudness": boolean    // Default false — see below
}

**You are the producer.** A producer inside the tool gives one host the floor at a time, pushes
talking points across the act, and steers the last turns to a landing. Those are *defaults* —
they exist because unsteered agents drift to 30-second turns and mutual agreement — but you will
usually write better direction than they do, and three fields on each act hand you the chair:

- `direction` — how to play this act, added to every host's instructions. "Let this one get
  heated." "No jokes, the subject is grim." "Rory should refuse to concede the point."
- `turn_notes` — `{"0": "...", "4": "..."}`, keyed by zero-based turn index, replacing the
  default note for that turn. This is the strongest lever in the tool: it is how you make turn 4
  a genuine objection rather than a topic change. Set `""` to say nothing that turn — except on
  the last act's closing turn, where the hosts wait for a cue and silence would end the episode
  mid-conversation. On the LAST act, a closing note you write has to cue the sign-off itself —
  the hosts are told not to wrap up until cued, so "Land it on the open question." leaves them
  waiting. Unless you set `closing_note`, a note on the last planned turn (`max_turns - 1`) takes
  over the closing, so it becomes your job to land the act — and it follows the closing turn if
  the act extends, rather than firing mid-act.
  Setting `turn_notes` at all pins the act to open on the first host in `hosts` (acts otherwise
  rotate who opens), because an index-keyed note is written against an assumed rotation. Notes on
  extension turns (indices at or past `max_turns`) are allowed and fire normally. A note on
  whichever turn the close lands on is superseded by the closing note (and logged), as is any
  note aimed past the close.
- `closing_note` — the note for whichever turn lands the act, wherever timing puts it. Set this
  when you want to direct the close *and* still steer `max_turns - 1` like any other turn: with
  it set, that index stops being a takeover. Without it, the index is the only way in, and the
  two intents cannot be separated.
- `speaking_order` — `["avery", "rory", "rory", "avery"]`, cycled. Lets a host follow their own
  point before handing back, instead of strict alternation.

You cannot steer live — the tool blocks while acts record in parallel, and a round-trip per turn
would break that — so put your direction in the rundown before recording. A good loop is:
`dry_run` → read the returned rundown → rewrite `direction`/`turn_notes` → record.

**Checkpointing and resume.** Every act is written to the audio directory the moment it
finishes, alongside a JSON sidecar holding its turns and usage. If the run is interrupted or
hits `max_cost_usd`, that audio is safe. Call again with `resume: true` and the same
`run_id` (it is in every result, and in the error payload on a cost abort) to record only
the missing acts.

**QC.** Enabled by default and cheap (~$0.005/minute). Each act's rendered audio is
transcribed with `gpt-transcribe` and compared two ways: a similarity score against what the
models reported saying (catches dropped audio), and a judge model reading the transcript
against the brief (catches skipped talking points, drift, and acts repeating each other —
the characteristic failure of parallel recording). `result.qc.flagged_acts` names anything
worth a listen; `qc_retry: true` re-records just those.

**Result.** `qc` comes first, with the flagged acts and a `next_step` for re-recording them. The
transcript and rundown are written to `transcript_file` and `rundown_file` in the audio
directory; pass `details: true` (beside `brief`, not inside it) to get both inline instead.
No tool reads those files, so when you need the text of a finished run, ask for it again without
recording anything: brief {"run_id": ..., "resume": true, "qc": false} with `details: true`.

**Validation.** The brief is schema-checked before anything runs, so a bad episode fails in
milliseconds rather than mid-recording. Rejected outright: duplicate act or host ids (they would
silently overwrite a checkpoint or collapse two speakers), a `speaking_order` naming a host that
is not in the episode, `turn_notes` on turns the act will never reach, ids/filenames containing
a path separator, and out-of-range budgets (`acts` 1-24, `target_minutes` <= 240,
`target_seconds` <= 2400 per act, positive `max_cost_usd`). Warned about but allowed: an unknown
voice, a model with no known price (the cost ceiling cannot fire), and an act with too few turns
to fill its duration. Read stderr — the warnings are the ones that cost you a re-record.

**Notes:**
- `normalize_loudness` defaults to FALSE here, unlike generate_podcast: acts recorded by the
  same models are already level, and per-act peak normalization can introduce jumps.
- Truncated turns are reported per act. If `truncated_turns` is high, raise `turn_tokens`.
- Memory scales with episode length (~48KB per second of audio, more with `stems`).

**Example (always do this first):**

{"premise": "why the plumbing under generative media is harder than the models",
 "acts": 3, "target_minutes": 6, "model": "gpt-realtime-2.1-mini", "dry_run": true}

**Then record, reusing the rundown the dry run returned:**

{"rundown": <rundown from the dry run>, "model": "gpt-realtime-2.1-mini",
 "max_cost_usd": 1.00, "stems": true}"""


# ==================== MEDIA VIEWER TOOL DESCRIPTIONS ====================

INSPECT_IMAGE = """Look at an image yourself — returns the picture as visual content, not metadata.

Use it to check your own work: whether a refinement actually changed what you asked
(create_image chains), whether an edit landed, whether rendered text is correct and
spelled right, or whether prepare_reference_image cropped the subject out before you
spend a video render on it. Every other image tool answers with a filename and a size;
this one answers with the image.

This is not view_media — that opens a player for the user. This shows you the image.

Parameters:
- filename: an image in the image directory (see list_reference_images)
- max_dimension: long-edge ceiling for what comes back, default 1568, max 2576.
  Cost scales with area: an image costs ceil(w/28) x ceil(h/28) visual tokens, so
  1568px is roughly 3100 tokens at worst and usually far less. Values above 2576
  are refused because the API downscales past that anyway
- region: [left, top, right, bottom] in ORIGINAL pixel coordinates, cropped before
  scaling. This is how you read small text — crop to the sign or the label and the
  crop gets the full pixel budget instead of the whole frame
- image_format: "png" (default, best for text), "webp", or "jpeg". Downgraded
  automatically if needed to stay under the size limit

Returns the image plus a one-line note: source dimensions, what was cropped or
scaled, the format and size delivered, and the visual-token cost. Trust the note
over the pixels when reporting dimensions — you are usually seeing a resized copy.

Typical flow:
  generate_image(prompt="a poster reading 'GRAND OPENING'")
  inspect_image("poster.png")                              # is the text right?
  inspect_image("poster.png", region=[400, 200, 1100, 400]) # zoom in to be sure
"""

INSPECT_VIDEO_FRAME = """Look at frames from a video — the only way to check what a render actually shows.

A video job reporting "completed" says nothing about whether the motion you asked
for happened, whether the subject stayed in frame, or whether the camera moved the
way the prompt described. This samples frames and returns them as visual content.

Parameters:
- filename: a downloaded video in the video directory (see list_local_videos)
- frames: how many evenly spaced frames, default 3, max 8. Samples the midpoints of
  equal slices, avoiding the first and last frames, which are the least informative
- timestamps: explicit offsets in seconds instead, e.g. [0.5, 3.0]. Overrides frames
- max_dimension: long-edge ceiling per frame, default 768. Three frames at this size
  cost about what one full-size still does

Returns each frame followed by its own note naming the timestamp. Needs ffmpeg on
PATH; raises a configuration error explaining how to install it if absent.

Typical flow:
  wait_for([video.id], download=True)
  inspect_video_frame("clip.mp4")                      # did the motion happen?
  inspect_video_frame("clip.mp4", timestamps=[0.0])    # check the opening frame
"""

WAIT_FOR = """Wait for long-running jobs to finish — one call instead of a polling loop.

Give it the ids that create_video / edit_video / extend_video (hf_*) and create_image
(resp_*) returned, in any mix, and it blocks server-side until every job reaches a terminal
state or the deadline passes, reporting progress to the client on every poll.
Prefer this over calling get_video_status / get_image_status repeatedly.

Parameters:
- ids: 1-20 job ids (hf_* or resp_*), waited on concurrently
- timeout: seconds to wait, default 240, max 1800. The deadline RETURNS rather than
  fails: jobs still running come back with timed_out=true and their last status;
  call wait_for again with the same ids to keep waiting
- download: when true, each job that completes within the deadline is also saved to
  the media directory in this same call (video: mp4; image: png), so the usual
  create -> wait -> download collapses into create -> wait_for(download=true)

Returns WaitResult:
- jobs: one entry per id, in input order — id, kind ("video"|"image"), status,
  done (terminal or errored), timed_out, progress (always null — neither provider reports one), error
  (a non-retryable API error such as an unknown id — reported per job, never
  failing the batch), download (filename etc. when downloaded)
- all_done: every job is terminal
- timed_out: at least one job is still running (wait again)
- timeout_s: the deadline that applied

Typical flow:
  a = create_video("a cat stretches")
  b = create_image("a lighthouse at dusk")
  wait_for([a.id, b.id], download=True)
  # -> both files on disk, or a timed_out flag telling you to call again"""

VIEW_MEDIA = """Open a media file in the interactive media viewer.

Opens a rich media player UI for viewing videos, listening to audio, or displaying images.
The viewer loads the file and renders it with native playback controls.

Parameters:
- media_type: Type of media to view — "video", "audio", or "image" (required)
- filename: Name of the file to open (required)
  * video files are in the videos directory
  * image files are in the images directory
  * audio files are in the audio directory

Use list_local_videos, list_reference_images, or list_audio_files to discover available files.

Returns metadata: filename, media_type, size_bytes, mime_type"""
