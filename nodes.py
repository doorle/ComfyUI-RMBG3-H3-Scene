"""Original-footage foreground composited over a native MiniMax H3 background."""
import logging
import math
import os
from pathlib import Path
import shutil
import subprocess

import av
import cv2
import numpy as np
import torch

import comfy.model_management
import comfy.samplers
import comfy.sd
import comfy.utils
import folder_paths
from comfy_api.latest import ComfyExtension, io, ui
from comfy_extras.nodes_custom_sampler import (
    BasicGuider, BasicScheduler, Noise_RandomNoise, SamplerCustomAdvanced,
)
from comfy_extras.nodes_fibo2 import TextEncodeFibo2
from comfy_extras.nodes_sam3 import SAM3_TrackToMask, SAM3_VideoTrack

CATEGORY = "RMBG3 + H3/真人保真换景"
CLIP = io.Custom("H3_SCENE_CLIP")
STAGES = ["1 · 预览原视频", "2 · 检查人物抠像", "3 · 生成并预览新背景", "4 · 合成人物保真成片"]
MODES = ["首帧 RMBG + SAM 跟踪（快速）", "逐帧 RMBG + 光流稳定（精细）"]
MATTE_PROMPT = ('{"edit_instruction": "Generate a detailed grayscale alpha matte. Map the opaque '
                'foreground to white and the background to black. Produce soft, anti-aliased '
                'grayscale gradients at the edges of the subject to represent fine details and transparency."}')


def input_path(name):
    root = Path(folder_paths.get_input_directory()).resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("请选择 input 文件夹内的视频。")
    return path


def video_files():
    root = Path(folder_paths.get_input_directory())
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*")
                  if p.is_file() and p.suffix.lower() in {".mp4", ".mov", ".webm", ".mkv", ".avi"})


def load_frames(path, start_seconds, frame_count, long_edge):
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"无法读取视频：{path.name}")
        first = round(start_seconds * fps)
        indices = first + np.floor(np.arange(frame_count) * fps / 24 + 0.5).astype(int)
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        current = first - 1
        frames = []
        for wanted in indices:
            while current < wanted:
                ok, frame = cap.read()
                current += 1
                if not ok:
                    raise ValueError(f"起点后的素材不足 {frame_count / 24:.2f} 秒，请减小帧数或提前起点。")
            h, w = frame.shape[:2]
            scale = long_edge / max(w, h)
            width = max(32, round(w * scale / 32) * 32)
            height = max(32, round(h * scale / 32) * 32)
            # Fit, with at most a small /32 alignment border; do not crop the person.
            scale = min(width / w, height / h)
            rw, rh = round(w * scale), round(h * scale)
            image = np.zeros((height, width, 3), np.uint8)
            x, y = (width - rw) // 2, (height - rh) // 2
            image[y:y + rh, x:x + rw] = cv2.cvtColor(
                cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR),
                cv2.COLOR_BGR2RGB)
            frames.append(image)
        return torch.from_numpy(np.stack(frames)).float().div_(255)
    finally:
        cap.release()


def stabilize_alpha(images, masks, strength):
    if strength == 0 or len(images) < 2:
        return masks
    rgb = (images.cpu().numpy()[..., :3] * 255).round().clip(0, 255).astype(np.uint8)
    gray = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in rgb]
    result = masks.cpu().numpy().copy()
    h, w = result.shape[1:]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    engine = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    for i in range(1, len(result)):
        comfy.model_management.throw_exception_if_processing_interrupted()
        flow = engine.calc(gray[i], gray[i - 1], None)
        mx, my = gx + flow[..., 0], gy + flow[..., 1]
        previous = cv2.remap(result[i - 1], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        previous_gray = cv2.remap(gray[i - 1], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        error = np.abs(previous_gray.astype(np.float32) - gray[i])
        # Reject occlusions and large alpha disagreements; never average unaligned frames.
        weight = (strength * np.exp(-error / 12) * (np.abs(previous - result[i]) < 0.2)
                  * (result[i] > 0.01) * (result[i] < 0.99))
        result[i] += (previous - result[i]) * weight
    return torch.from_numpy(result)


def composite(source, background, masks):
    if source.shape != background.shape or source.shape[:3] != masks.shape:
        raise ValueError("原片、新背景和遮罩的尺寸及帧数必须一致。")
    alpha = masks.cpu().clamp(0, 1).unsqueeze(-1)
    return source.cpu()[..., :3] * alpha + background.cpu()[..., :3] * (1 - alpha)


def save_video(frames, info, prefix, keep_audio):
    output_root = Path(folder_paths.get_output_directory()).resolve()
    if not (output_root / prefix).resolve().is_relative_to(output_root):
        raise ValueError("输出前缀必须位于 output 文件夹内。")
    directory, name, counter, subfolder, _ = folder_paths.get_save_image_path(
        prefix, str(output_root), frames.shape[2], frames.shape[1])
    filename = f"{name}_{counter:05}_.mp4"
    target = Path(directory) / filename
    source_path = input_path(info["video"])
    with av.open(str(source_path)) as source:
        has_audio = bool(source.streams.audio)
    with_audio = keep_audio and has_audio
    raw_path = target.with_suffix(".silent.mp4") if with_audio else target
    with av.open(str(raw_path), "w") as container:
        stream = container.add_stream("libx264", rate=24)
        stream.width, stream.height = frames.shape[2], frames.shape[1]
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "17", "preset": "fast"}
        for image in frames:
            rgb = image.cpu().numpy()[..., :3]
            frame = av.VideoFrame.from_ndarray((rgb.clip(0, 1) * 255).round().astype(np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    if with_audio:
        executable = shutil.which("ffmpeg")
        if executable is None:
            import imageio_ffmpeg
            executable = imageio_ffmpeg.get_ffmpeg_exe()
        command = [executable, "-hide_banner", "-loglevel", "error", "-y", "-i", str(raw_path),
                   "-ss", str(info["start_seconds"]), "-i", str(source_path),
                   "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac",
                   "-af", "apad", "-t", str(len(frames) / 24), "-movflags", "+faststart", str(target)]
        process = subprocess.run(command, capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        if process.returncode:
            raise RuntimeError("合并原音频失败：" + process.stderr.decode("utf-8", errors="replace")[-1200:])
        raw_path.unlink()
    return ui.PreviewVideo([ui.SavedResult(filename, subfolder, io.FolderType.output)])


class H3SceneLoadVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="H3SceneLoadVideo", display_name="真人换景 · 载入视频", category=CATEGORY,
            inputs=[io.Combo.Input("video", options=video_files(), upload=io.UploadType.video),
                    io.Float.Input("start_seconds", default=0, min=0, max=86400, step=0.1),
                    io.Int.Input("frame_count", default=56, min=5, max=362, step=17,
                                 tooltip="H3 使用 17k+5 帧；56 帧约 2.33 秒，124 帧约 5.17 秒。"),
                    io.Int.Input("long_edge", default=768, min=256, max=2048, step=32)],
            outputs=[io.Image.Output(display_name="原视频"), CLIP.Output(display_name="片段信息"),
                     io.Int.Output(display_name="宽"), io.Int.Output(display_name="高"), io.Int.Output(display_name="帧数")])

    @classmethod
    def fingerprint_inputs(cls, video, **kwargs):
        stat = input_path(video).stat()
        return stat.st_mtime_ns, stat.st_size

    @classmethod
    def execute(cls, video, start_seconds, frame_count, long_edge):
        # Align upward, exactly like the native H3 latent node.
        frame_count += (5 - frame_count) % 17
        frames = load_frames(input_path(video), start_seconds, frame_count, long_edge)
        info = {"video": video, "start_seconds": start_seconds}
        return io.NodeOutput(frames, info, frames.shape[2], frames.shape[1], len(frames))


class RMBG3VideoMatte(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="RMBG3VideoMatte", display_name="RMBG 3.0 · 视频人物抠像", category=CATEGORY,
            inputs=[io.Image.Input("images"), io.Model.Input("model"), io.Clip.Input("clip"), io.Vae.Input("vae"),
                    io.Combo.Input("mode", options=MODES),
                    io.String.Input("sam_checkpoint", default="sam3.1_multiplex_fp16.safetensors"),
                    io.Float.Input("matte_megapixels", default=1.0, min=0.25, max=1.5, step=0.05),
                    io.Float.Input("temporal_strength", default=0.15, min=0, max=0.5, step=0.05),
                    io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff)],
            outputs=[io.Mask.Output(display_name="逐帧前景 Alpha")])

    @classmethod
    def execute(cls, images, model, clip, vae, mode, sam_checkpoint, matte_megapixels, temporal_strength, seed):
        h, w = images.shape[1:3]
        scale = math.sqrt(matte_megapixels * 1_000_000 / (h * w))
        mw, mh = max(16, round(w * scale / 16) * 16), max(16, round(h * scale / 16) * 16)
        count = 1 if mode == MODES[0] else len(images)
        sigmas = BasicScheduler.execute(model, "simple", 4, 1.0)[0]
        sampler = comfy.samplers.ksampler("euler")
        progress = comfy.utils.ProgressBar(count)
        mattes = []
        for i in range(count):
            comfy.model_management.throw_exception_if_processing_interrupted()
            reference = comfy.utils.common_upscale(images[i:i + 1, ..., :3].movedim(-1, 1), mw, mh,
                                                    "lanczos", "disabled").movedim(1, -1)
            positive, _, latent = TextEncodeFibo2.execute(clip=clip, prompt=MATTE_PROMPT, vae=vae,
                                                        images={"image_1": reference}, width=mw, height=mh)
            guider = BasicGuider.execute(model, positive)[0]
            sampled = SamplerCustomAdvanced.execute(Noise_RandomNoise(seed), guider, sampler, sigmas, latent)[0]
            decoded = vae.decode(sampled["samples"]).cpu()
            gray = (decoded[..., :3] * torch.tensor([0.299, 0.587, 0.114])).sum(-1)
            matte = torch.nn.functional.interpolate(gray.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False)[:, 0]
            matte = matte.clamp(0, 1)
            matte[matte < 1 / 255] = 0
            matte[matte > 254 / 255] = 1
            if not (matte > 0.5).any():
                raise ValueError(f"第 {i + 1} 帧 RMBG 遮罩为空，请检查模型与素材。")
            mattes.append(matte[0])
            progress.update(1)
            logging.info("RMBG3 matte %s/%s", i + 1, count)
            del positive, latent, guider, sampled, decoded
        masks = torch.stack(mattes)
        if mode == MODES[0] and len(images) > 1:
            path = folder_paths.get_full_path_or_raise("checkpoints", sam_checkpoint)
            sam = comfy.sd.load_checkpoint_guess_config(path, output_vae=False, output_clip=False)[0]
            tracks = SAM3_VideoTrack.execute(images=images, model=sam, initial_mask=(masks[:1] >= 0.5).float(),
                                            detection_threshold=0.5, max_objects=1, detect_interval=12)[0]
            masks = SAM3_TrackToMask.execute(tracks, object_indices="")[0].cpu()
            masks = torch.from_numpy(np.stack([cv2.GaussianBlur(mask.numpy(), (5, 5), 0.8) for mask in masks]))
            masks[0] = mattes[0]
            del tracks, sam
        if masks.shape != images.shape[:3]:
            raise ValueError("跟踪结果与原视频帧数不一致。")
        return io.NodeOutput(stabilize_alpha(images, masks, temporal_strength))


class H3SceneMattePreview(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="H3SceneMattePreview", display_name="真人换景 · 原片 / Alpha / 抠像对照", category=CATEGORY,
            inputs=[io.Image.Input("images"), io.Mask.Input("masks")], outputs=[io.Image.Output()])

    @classmethod
    def execute(cls, images, masks):
        h, w = images.shape[1:3]
        yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        checker = (((xx // 16 + yy // 16) % 2) * 0.18 + 0.35).float()
        background = checker[None, ..., None].expand(len(images), h, w, 3)
        cutout = composite(images, background, masks)
        return io.NodeOutput(torch.cat([images.cpu()[..., :3], masks.cpu().unsqueeze(-1).expand(-1, -1, -1, 3), cutout], dim=2))


class H3ScenePrompt(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="H3ScenePrompt", display_name="真人换景 · 描述新背景", category=CATEGORY,
            inputs=[io.String.Input("scene", multiline=True, default="A modern television studio with a softly illuminated blue video wall, elegant architectural panels, subtle animated light gradients, realistic soft daylight, eye-level camera, shallow depth of field.")],
            outputs=[io.String.Output(display_name="H3 空场景提示词")])

    @classmethod
    def execute(cls, scene):
        return io.NodeOutput("A photorealistic empty background plate for a presenter video. " + scene +
                             " Locked-off tripod camera, stable perspective and framing throughout. The environment has subtle natural motion. "
                             "Keep the center foreground clear for compositing a person. No people, no human silhouettes, no faces, "
                             "no mannequins, no readable text, no logos, no cuts.")


class H3SceneComposite(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="H3SceneComposite", display_name="真人换景 · 保留原人物合成", category=CATEGORY,
            inputs=[io.Image.Input("source"), io.Image.Input("background"), io.Mask.Input("masks")],
            outputs=[io.Image.Output(display_name="人物保真成片")])

    @classmethod
    def execute(cls, source, background, masks):
        return io.NodeOutput(composite(source, background, masks))


class H3SceneOutput(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="H3SceneOutput", display_name="真人换景 · 分阶段运行与预览", category=CATEGORY,
            inputs=[io.Image.Input("source"), CLIP.Input("clip_info"), io.Combo.Input("stage", options=STAGES),
                    io.String.Input("filename_prefix", default="RMBG3_H3_Scene/person_scene"),
                    io.Boolean.Input("keep_original_audio", default=True),
                    io.Image.Input("matte_preview", optional=True, lazy=True),
                    io.Image.Input("background", optional=True, lazy=True),
                    io.Image.Input("result", optional=True, lazy=True)],
            is_output_node=True)

    @classmethod
    def check_lazy_status(cls, stage, matte_preview=None, background=None, result=None, **kwargs):
        name = {STAGES[1]: "matte_preview", STAGES[2]: "background", STAGES[3]: "result"}.get(stage)
        value = {"matte_preview": matte_preview, "background": background, "result": result}.get(name)
        return [name] if name is not None and value is None else []

    @classmethod
    def execute(cls, source, clip_info, stage, filename_prefix, keep_original_audio=True,
                matte_preview=None, background=None, result=None):
        frames = {STAGES[0]: source, STAGES[1]: matte_preview, STAGES[2]: background, STAGES[3]: result}[stage]
        if frames is None:
            raise ValueError("当前阶段的输入未连接。")
        suffix = ["_source", "_matte_preview", "_background", "_composite"][STAGES.index(stage)]
        preview = save_video(frames, clip_info, filename_prefix + suffix,
                             keep_original_audio and stage != STAGES[2])
        return io.NodeOutput(ui=preview)


class SceneExtension(ComfyExtension):
    async def get_node_list(self):
        return [H3SceneLoadVideo, RMBG3VideoMatte, H3SceneMattePreview, H3ScenePrompt, H3SceneComposite, H3SceneOutput]
