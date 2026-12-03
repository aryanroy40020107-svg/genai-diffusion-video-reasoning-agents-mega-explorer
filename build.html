#!/usr/bin/env python3
import difflib
import html
import json
import os
import pathlib
import re
import sys
from collections import defaultdict

VERSION_META = [
    # --- 1. HUGGINGFACE DIFFUSERS: IMAGE & VIDEO DIFFUSION (6 Milestones) ---
    {"tag": "diffusers-v0.1", "era": "Diffusers 1 (2022 Birth): DDPM Scheduler, UNet2D & Stable Diffusion v1", "notes": "Original PyTorch UNet2DConditionModel, DDPMScheduler, and latent StableDiffusionPipeline.", "repo_label": "huggingface/diffusers", "start_files": ["src/diffusers/models/unet_2d_condition.py", "src/diffusers/schedulers/scheduling_ddpm.py", "src/diffusers/pipelines/stable_diffusion/pipeline_stable_diffusion.py"]},
    {"tag": "diffusers-v0.14", "era": "Diffusers 2 (2023 Breakthrough): ControlNet Spatial Conditioning & DPM-Solver", "notes": "Added zero-convolution ControlNetModel structural guidance and fast ODE DPM-Solver++.", "repo_label": "huggingface/diffusers", "start_files": ["src/diffusers/models/controlnet.py", "src/diffusers/schedulers/scheduling_dpmsolver_multistep.py"]},
    {"tag": "diffusers-v0.19", "era": "Diffusers 3 (2023): SDXL Dual-Encoder UNet & Refiner Architecture", "notes": "Scaled latent diffusion to 1024px via dual CLIP encoders, micro-conditioning, and SDXL Refiner.", "repo_label": "huggingface/diffusers", "start_files": ["src/diffusers/pipelines/stable_diffusion_xl/pipeline_stable_diffusion_xl.py", "src/diffusers/models/unet_2d_condition.py"]},
    {"tag": "diffusers-v0.25", "era": "Diffusers 4 (2024 Breakthrough): AnimateDiff, Stable Video Diffusion & LCM", "notes": "Introduced temporal 3D motion attention (UNetMotionModel), SVD video generation, and 4-step LCM.", "repo_label": "huggingface/diffusers", "start_files": ["src/diffusers/pipelines/stable_video_diffusion/pipeline_stable_video_diffusion.py", "src/diffusers/models/unet_spatio_temporal_condition.py"]},
    {"tag": "diffusers-v0.30", "era": "Diffusers 5 (2024 Breakthrough): Diffusion Transformers (SD3 & FLUX.1 DiT)", "notes": "Replaced convolutional UNets with MMDiT (SD3) and rectified flow-matching FluxTransformer2DModel.", "repo_label": "huggingface/diffusers", "start_files": ["src/diffusers/models/transformers/transformer_flux.py", "src/diffusers/models/transformers/transformer_sd3.py", "src/diffusers/pipelines/flux/pipeline_flux.py"]},
    {"tag": "diffusers-latest", "era": "Diffusers 6 (Modern): Unified Video DiT (CogVideoX/Wan/Hunyuan) & Quantization", "notes": "Modern 3D causal VAE + Diffusion Transformer video/image pipelines and CPU/FP8 offloading.", "repo_label": "huggingface/diffusers", "start_files": ["src/diffusers/models/transformers/transformer_flux.py", "src/diffusers/pipelines/flux/pipeline_flux.py", "src/diffusers/models/autoencoders/autoencoder_kl.py"]},

    # --- 2. COMFYUI: NODE-GRAPH LATENT EXECUTION & MEMORY OFFLOAD (5 Milestones) ---
    {"tag": "comfyui-v0.0.1", "era": "ComfyUI 1 (2023 Birth): Pure-Python Latent DAG & ModelPatcher", "notes": "Node-based diffusion graph executor (execution.py) and non-destructive LoRA/weight ModelPatcher.", "repo_label": "comfyanonymous/ComfyUI", "start_files": ["execution.py", "comfy/model_patcher.py", "comfy/sd.py"]},
    {"tag": "comfyui-v0.1.0", "era": "ComfyUI 2 (2024): Dynamic VRAM/RAM Smart Offloading & Custom Samplers", "notes": "Automated GPU-to-CPU tensor paging (model_management.py) enabling huge models on modest VRAM.", "repo_label": "comfyanonymous/ComfyUI", "start_files": ["comfy/model_management.py", "comfy/samplers.py", "execution.py"]},
    {"tag": "comfyui-v0.2.0", "era": "ComfyUI 3 (2024 Breakthrough): Flux/SD3 DiT & FP8 Dynamic Weight Casting", "notes": "Added Flux/SD3 guidance nodes and on-the-fly FP8/FP16 linear ops casting (comfy/ops.py).", "repo_label": "comfyanonymous/ComfyUI", "start_files": ["comfy/ops.py", "comfy/model_management.py", "comfy/ldm/flux/model.py"]},
    {"tag": "comfyui-v0.3.0", "era": "ComfyUI 4 (2025): Async Graph Execution Caching & Video Latent Nodes", "notes": "Incremental subgraph caching, dynamic prompt expansion, and native video diffusion scheduling.", "repo_label": "comfyanonymous/ComfyUI", "start_files": ["execution.py", "comfy_execution/graph.py", "comfy/model_management.py"]},
    {"tag": "comfyui-latest", "era": "ComfyUI 5 (Modern): Production Multi-Modal Node Graph & Memory Engine", "notes": "Modern ComfyUI DAG scheduler, ModelPatcher, custom FP8/GGUF ops, and video samplers.", "repo_label": "comfyanonymous/ComfyUI", "start_files": ["execution.py", "comfy/model_management.py", "comfy/model_patcher.py", "comfy/samplers.py"]},

    # --- 3. OPENCV: C++ COMPUTER VISION, SIMD & IMAGE/VIDEO EDITING (6 Milestones) ---
    {"tag": "opencv-2.4", "era": "OpenCV 1 (Classic C++): Reference-Counted cv::Mat & Imgproc Kernels", "notes": "Classic C++ cv::Mat matrix header/allocator, Gaussian/Canny filters, and geometric warps.", "repo_label": "opencv/opencv", "start_files": ["modules/core/src/matrix.cpp", "modules/imgproc/src/smooth.cpp", "modules/imgproc/src/imgwarp.cpp"]},
    {"tag": "opencv-3.4", "era": "OpenCV 2 (Breakthrough 1): Transparent API (UMat OpenCL) & DNN Module", "notes": "Introduced zero-copy CPU/OpenCL cv::UMat and deep neural network (ONNX/Caffe/TF) inference.", "repo_label": "opencv/opencv", "start_files": ["modules/core/src/umatrix.cpp", "modules/dnn/src/dnn.cpp", "modules/imgproc/src/color.cpp"]},
    {"tag": "opencv-4.0", "era": "OpenCV 3 (Breakthrough 2): Pure C++11 Core & Graph-API (G-API)", "notes": "Modernized C++11 codebase with pipelined graph execution and QR/optical-flow algorithms.", "repo_label": "opencv/opencv", "start_files": ["modules/core/src/matrix.cpp", "modules/dnn/src/dnn.cpp", "modules/video/src/lkpyramid.cpp"]},
    {"tag": "opencv-4.5", "era": "OpenCV 4 (Breakthrough 3): Universal SIMD Intrinsics (AVX2/NEON) & CUDA DNN", "notes": "Unified cross-platform SIMD vectorization (hal/intrin.hpp) and NVIDIA CUDA DNN backend.", "repo_label": "opencv/opencv", "start_files": ["modules/core/include/opencv2/core/hal/intrin.hpp", "modules/dnn/src/dnn.cpp", "modules/imgproc/src/resize.cpp"]},
    {"tag": "opencv-4.9", "era": "OpenCV 5 (2024): Modern DNN Graph Fusion & Real-Time Object Tracking", "notes": "Operator fusion in cv::dnn, NanoTrack/DaSiamRPN trackers, and high-speed image/video codecs.", "repo_label": "opencv/opencv", "start_files": ["modules/dnn/src/dnn.cpp", "modules/video/src/tracking/tracker_nano.cpp", "modules/imgproc/src/imgwarp.cpp"]},
    {"tag": "opencv-latest", "era": "OpenCV 6 (Modern): Production C++ Core, SIMD Imgproc, DNN & Video", "notes": "Modern OpenCV C++ engine powering real-time image/video editing, filtering, and neural inference.", "repo_label": "opencv/opencv", "start_files": ["modules/core/src/matrix.cpp", "modules/core/include/opencv2/core/hal/intrin.hpp", "modules/imgproc/src/resize.cpp", "modules/dnn/src/dnn.cpp"]},

    # --- 4. FACE-SWAP, IDENTITY & SUPER-RESOLUTION RESTORATION (5 Milestones) ---
    {"tag": "insightface-v0.2", "era": "InsightFace 1 (Birth): RetinaFace Detector & ArcFace Angular Margin", "notes": "Single-stage RetinaFace localization and additive angular margin loss for face identity vectors.", "repo_label": "deepinsight/insightface", "start_files": ["python-package/insightface/app/face_analysis.py", "python-package/insightface/model_zoo/arcface_onnx.py"]},
    {"tag": "insightface-v0.7", "era": "InsightFace 2 (Breakthrough): InSwapper Latent Face-Swap & 106 Landmarks", "notes": "ONNXRuntime InSwapper latent identity injection, 2D/3D landmark alignment, and face parsing.", "repo_label": "deepinsight/insightface", "start_files": ["python-package/insightface/model_zoo/inswapper.py", "python-package/insightface/app/face_analysis.py", "python-package/insightface/utils/face_align.py"]},
    {"tag": "insightface-latest", "era": "InsightFace 3 (Modern): Production FaceAnalysis, Detection & Swap Pipeline", "notes": "Modern multi-model face detection, alignment, recognition, and latent swap execution engine.", "repo_label": "deepinsight/insightface", "start_files": ["python-package/insightface/app/face_analysis.py", "python-package/insightface/model_zoo/inswapper.py", "python-package/insightface/model_zoo/retinaface.py"]},
    {"tag": "realesrgan-v0.1", "era": "Real-ESRGAN 1 (Birth): RRDBNet Blind Super-Resolution & U-Net Discriminator", "notes": "High-order degradation modeling with Residual-in-Residual Dense Blocks for artifact removal.", "repo_label": "xinntao/Real-ESRGAN", "start_files": ["realesrgan/utils.py", "realesrgan/models/realesrgan_model.py"]},
    {"tag": "realesrgan-latest", "era": "Real-ESRGAN 2 (Modern): Tiled Ultra-HD Image & Video Frame Restoration", "notes": "Memory-safe tiled super-resolution (RealESRGANer) with seamless overlap blending for 4K video.", "repo_label": "xinntao/Real-ESRGAN", "start_files": ["realesrgan/utils.py", "realesrgan/archs/srvgg_arch.py"]},

    # --- 5. VLLM: PAGEDATTENTION & REASONING INFERENCE ENGINE (5 Milestones) ---
    {"tag": "vllm-v0.2", "era": "vLLM 1 (2023 Birth): PagedAttention Virtual KV-Cache & Continuous Batching", "notes": "OS-inspired virtual memory block tables (BlockSpaceManager) eliminating KV-cache fragmentation.", "repo_label": "vllm-project/vllm", "start_files": ["vllm/core/block_manager.py", "vllm/core/scheduler.py", "vllm/engine/llm_engine.py"]},
    {"tag": "vllm-v0.4", "era": "vLLM 2 (2024 Breakthrough): Speculative Decoding, FlashAttention & FP8/AWQ", "notes": "Added draft-model speculative decoding, Marlin/AWQ/FP8 kernels, and prefix caching.", "repo_label": "vllm-project/vllm", "start_files": ["vllm/core/scheduler.py", "vllm/spec_decode/spec_decode_worker.py", "vllm/engine/llm_engine.py"]},
    {"tag": "vllm-v0.6", "era": "vLLM 3 (2024 Breakthrough): Chunked Prefill & Zero-Overhead Step Scheduling", "notes": "Fused prefill/decode chunked batching and asynchronous multi-step GPU scheduling.", "repo_label": "vllm-project/vllm", "start_files": ["vllm/core/scheduler.py", "vllm/engine/llm_engine.py", "vllm/worker/model_runner.py"]},
    {"tag": "vllm-v0.8", "era": "vLLM 4 (2025 Breakthrough): V1 EngineCore & Reasoning Token Parsers", "notes": "Re-architected V1 multiprocess EngineCore, unified KV block pool, and DeepSeek-R1 reasoning parsers.", "repo_label": "vllm-project/vllm", "start_files": ["vllm/v1/engine/core.py", "vllm/v1/core/sched/scheduler.py", "vllm/reasoning/deepseek_r1_reasoning_parser.py"]},
    {"tag": "vllm-latest", "era": "vLLM 5 (Modern): Production V1 EngineCore, KV Cache & Multi-Modal Inference", "notes": "Modern vLLM V1 architecture uniting zero-copy IPC, prefix-aware block allocation, and reasoning.", "repo_label": "vllm-project/vllm", "start_files": ["vllm/v1/engine/core.py", "vllm/v1/core/sched/scheduler.py", "vllm/v1/core/kv_cache_manager.py"]},

    # --- 6. REASONING RLVR (GRPO) & TRITON KERNEL FUSION (4 Milestones) ---
    {"tag": "open-r1-v0.1", "era": "Open-R1 1 (2025 Birth): DeepSeek-R1 GRPO Verifiable Reward RL Trainer", "notes": "Open-source Group Relative Policy Optimization (GRPO) training loop with math/code verifiers.", "repo_label": "huggingface/open-r1", "start_files": ["src/open_r1/grpo.py", "src/open_r1/rewards.py", "src/open_r1/sft.py"]},
    {"tag": "open-r1-latest", "era": "Open-R1 2 (Modern): Production Reasoning RLVR, Math/Code Verifiers & Distillation", "notes": "Modern reasoning post-training pipeline with verifiable reward functions and vLLM rollout sync.", "repo_label": "huggingface/open-r1", "start_files": ["src/open_r1/grpo.py", "src/open_r1/rewards.py"]},
    {"tag": "unsloth-2024", "era": "Unsloth 1 (Breakthrough): Hand-Written Triton Fused RoPE, RMSNorm & SwiGLU", "notes": "Custom OpenAI Triton backward/forward kernels cutting LLM fine-tuning VRAM by 70%.", "repo_label": "unslothai/unsloth", "start_files": ["unsloth/kernels/rope_embedding.py", "unsloth/kernels/rms_layernorm.py", "unsloth/kernels/cross_entropy_loss.py"]},
    {"tag": "unsloth-latest", "era": "Unsloth 2 (Modern): Triton Fused Kernels & Low-VRAM GRPO Reasoning", "notes": "Modern Triton kernel suite and memory-efficient reinforcement learning for reasoning models.", "repo_label": "unslothai/unsloth", "start_files": ["unsloth/kernels/rope_embedding.py", "unsloth/kernels/rms_layernorm.py", "unsloth/models/llama.py"]},

    # --- 7. BARE-BONES AI AGENTS & SANDBOXED EXECUTION LOOPS (5 Milestones) ---
    {"tag": "langgraph-0.1", "era": "LangGraph 1 (2024 Birth): Pregel/BSP Cyclic StateGraph & Checkpointers", "notes": "Deterministic cyclic agent state machine inspired by Google Pregel with persistent checkpoints.", "repo_label": "langchain-ai/langgraph", "start_files": ["libs/langgraph/langgraph/graph/state.py", "libs/langgraph/langgraph/pregel/__init__.py"]},
    {"tag": "langgraph-latest", "era": "LangGraph 2 (Modern): Functional Agent API, Interrupts & Durable Memory", "notes": "Modern cyclic agent runtime supporting human-in-the-loop interrupts, streaming, and subgraphs.", "repo_label": "langchain-ai/langgraph", "start_files": ["libs/langgraph/langgraph/graph/state.py", "libs/langgraph/langgraph/pregel/main.py"]},
    {"tag": "autogen-v0.2", "era": "AutoGen 1 (2023 Birth): ConversableAgent & Multi-Agent GroupChat Loop", "notes": "Foundational multi-agent conversation protocol with code-execution reply hooks.", "repo_label": "microsoft/autogen", "start_files": ["autogen/agentchat/conversable_agent.py", "autogen/agentchat/groupchat.py"]},
    {"tag": "autogen-latest", "era": "AutoGen 2 (Modern v0.4+ Breakthrough): Async Event-Driven Actor Runtime", "notes": "Re-architected around asynchronous message-passing actors (autogen_core) and team topologies.", "repo_label": "microsoft/autogen", "start_files": ["python/packages/autogen-core/src/autogen_core/_routed_agent.py", "python/packages/autogen-agentchat/src/autogen_agentchat/agents/_assistant_agent.py"]},
    {"tag": "openhands-latest", "era": "OpenHands (Modern Coding Agent): Event-Stream Controller & CodeAct Loop", "notes": "Autonomous software-engineering agent pairing an EventStream state loop with sandboxed bash/code actions.", "repo_label": "All-Hands-AI/OpenHands", "start_files": ["openhands/controller/agent_controller.py", "openhands/agenthub/codeact_agent/codeact_agent.py", "openhands/events/stream.py"]},
]

MACHINE_HOTSPOTS = [
    ("diffusers-latest", "src/diffusers/models/transformers/transformer_flux.py", "FLUX.1 Multimodal Diffusion Transformer (MMDiT) rectified-flow blocks"),
    ("comfyui-latest", "comfy/model_management.py", "Dynamic GPU VRAM / Host RAM smart tensor offloading & model lifecycle controller"),
    ("opencv-latest", "modules/core/include/opencv2/core/hal/intrin.hpp", "Cross-architecture C++ Universal SIMD Intrinsics (AVX2, AVX-512, ARM NEON)"),
    ("insightface-latest", "python-package/insightface/model_zoo/inswapper.py", "Latent identity injection face-swapping ONNX model & affine inverse warp"),
    ("vllm-latest", "vllm/v1/core/kv_cache_manager.py", "PagedAttention virtual-memory KV-cache block table & prefix-hash allocator"),
    ("open-r1-latest", "src/open_r1/grpo.py", "Group Relative Policy Optimization (GRPO) verifiable reasoning RL training loop"),
    ("unsloth-latest", "unsloth/kernels/rope_embedding.py", "Hand-written OpenAI Triton fused Rotary Position Embedding (RoPE) GPU kernel"),
    ("openhands-latest", "openhands/controller/agent_controller.py", "Autonomous event-stream agent step loop, action dispatch & observation state machine"),
]

VERSIONS = [v["tag"] for v in VERSION_META]
VALID_EXTS = (".py", ".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp")
SKIP_DIRS = {".git", "test", "tests", "doc", "docs", "third_party", "benchmark", "examples"}

IGNORE_WORDS = {
    "if", "else", "elif", "for", "while", "do", "switch", "case", "default", "break",
    "continue", "return", "goto", "sizeof", "typedef", "struct", "union", "enum",
    "class", "namespace", "template", "typename", "using", "public", "private",
    "protected", "virtual", "override", "final", "static", "extern", "const",
    "constexpr", "volatile", "inline", "void", "char", "short", "int", "long",
    "float", "double", "bool", "auto", "signed", "unsigned", "NULL", "nullptr",
    "true", "false", "uint8_t", "uint16_t", "uint32_t", "uint64_t", "int32_t",
    "int64_t", "size_t", "def", "import", "from", "as", "pass", "None", "True",
    "False", "self", "cls", "std", "torch", "nn", "np", "cv"
}

CORE_PRIMITIVES = {
    "UNet2DConditionModel", "FluxTransformer2DModel", "ControlNetModel", "DDPMScheduler",
    "ModelPatcher", "PromptExecutor", "Mat", "UMat", "Net", "FaceAnalysis", "INSwapper",
    "RealESRGANer", "EngineCore", "Scheduler", "KVCacheManager", "GRPOTrainer",
    "StateGraph", "Pregel", "RoutedAgent", "AgentController", "CodeActAgent"
}

ARCH_IFDEF_RE = re.compile(r"^\s*#\s*(?:if|ifdef|elif)\b.*(?:__CUDACC__|__AVX2__|__AVX512F__|__ARM_NEON|CV_SIMD|HAVE_CUDA|HAVE_OPENCL)")

BROAD_DEF_RE = re.compile(
    r"^\s*(?:"
    r"#\s*define\s+([a-zA-Z_]\w{2,})"
    r"|(?:public|private|protected|export|default|abstract|final|override|static|async|virtual|inline|extern|\s)*"
    r"(?:def|class|struct|enum|union|trait|interface|type)\s+([a-zA-Z_]\w{2,})"
    r"|(?:public|private|protected|override|static|async|\s)*([a-zA-Z_]\w{2,})\s*\([^;{}]*\)\s*(?::\s*[\w<>\[\],\s|?]+)?\s*\{?\s*$"
    r")"
)

ANY_IMPORT_RE = re.compile(
    r"""^\s*(?:#\s*include\s*[<"]([^>"]+)[>"]|(?:from|import)\s+([a-zA-Z0-9_./@-]+))"""
)


def scan_dir(base_dir: pathlib.Path):
    files = {}
    if not base_dir.exists():
        return files
    for root, dirs, filenames in os.walk(base_dir):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for fname in filenames:
            if fname.endswith(VALID_EXTS) and not fname.startswith("test_"):
                full_path = pathlib.Path(root) / fname
                rel_path = full_path.relative_to(base_dir).as_posix()
                files[rel_path] = full_path.read_text(encoding="utf-8", errors="replace")
    return files


def index_version(files: dict):
    defs = defaultdict(list)
    tooltips = {}
    for path, text in files.items():
        for idx, line in enumerate(text.splitlines(), 1):
            stripped = line.lstrip()
            if not stripped or stripped.startswith(("//", "/*", "*", "if", "for", "while", "switch", "catch", "return")):
                continue
            m = BROAD_DEF_RE.match(line)
            if m:
                sym = next((g for g in m.groups() if g), None)
                if sym and sym not in IGNORE_WORDS and len(sym) >= 3:
                    defs[sym].append([path, idx])
                    tooltips.setdefault(sym, stripped[:120])

    known = set(defs.keys())
    def_locs = {tuple(loc) for locs in defs.values() for loc in locs}
    refs = defaultdict(list)

    for path, text in files.items():
        for idx, line in enumerate(text.splitlines(), 1):
            code_part = line.split("//")[0].split("#")[0]
            for m in re.finditer(r"\b([a-zA-Z_]\w{2,})\b", code_part):
                w = m.group(1)
                if w in known and len(refs[w]) < 400 and (path, idx) not in def_locs:
                    refs[w].append([path, idx])

    xref = {sym: {"defs": defs[sym][:50], "refs": refs[sym]} for sym in known}
    return xref, tooltips


def compute_added_lines(prev_text: str | None, cur_text: str) -> set:
    if not prev_text:
        return set()
    added = set()
    matcher = difflib.SequenceMatcher(None, prev_text.splitlines(), cur_text.splitlines(), autojunk=False)
    for tag, _, _, j1, j2 in matcher.get_opcodes():
        if tag in ("insert", "replace"):
            added.update(range(j1 + 1, j2 + 1))
    return added


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{tag} — {path}</title>
<style>
  body {{ margin: 0; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; background: #0d1117; color: #c9d1d9; display: flex; flex-direction: column; height: 100vh; }}
  header {{ background: #161b22; padding: 10px 16px; border-bottom: 1px solid #30363d; display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }}
  select, button, input {{ background: #21262d; color: #c9d1d9; border: 1px solid #30363d; border-radius: 6px; padding: 4px 10px; cursor: pointer; }}
  .pills {{ display: flex; flex-wrap: wrap; gap: 6px; padding: 6px 16px; background: #161b22; border-bottom: 1px solid #30363d; }}
  .pill {{ background: #1f6feb22; color: #58a6ff; padding: 2px 8px; border-radius: 12px; font-size: 12px; text-decoration: none; }}
  .workspace {{ display: flex; flex: 1; overflow: hidden; }}
  .code-pane {{ flex: 1; overflow: auto; padding: 12px 0; }}
  .line {{ display: flex; padding: 0 16px; line-height: 1.45; font-size: 13px; white-space: pre; }}
  .line:target {{ background: #bb800933; }}
  .line.added {{ border-left: 3px solid #3fb950; background: #2ea04315; }}
  .line.arch-hw {{ border-left: 3px solid #d29922; background: #d2992218; }}
  .lno {{ width: 52px; color: #6e7681; text-decoration: none; user-select: none; flex-shrink: 0; }}
  .sym {{ color: #79c0ff; cursor: pointer; }}
  .sym:hover {{ text-decoration: underline; }}
  .ipc {{ color: #ff7b72; font-weight: bold; cursor: pointer; }}
  .inc {{ color: #a5d6ff; text-decoration: underline; }}
  #xref-modal {{ display: none; position: fixed; bottom: 16px; right: 24px; width: 460px; max-height: 55vh; overflow: auto; background: #161b22; border: 1px solid #58a6ff; border-radius: 8px; padding: 12px; z-index: 50; box-shadow: 0 8px 24px #000000aa; }}
  #notes-drawer {{ width: 360px; background: #161b22; border-left: 1px solid #30363d; padding: 12px; display: none; flex-direction: column; gap: 8px; overflow-y: auto; }}
  textarea {{ flex: 1; min-height: 140px; background: #0d1117; color: #c9d1d9; border: 1px solid #30363d; border-radius: 6px; padding: 8px; font-family: sans-serif; }}
  .drop-zone {{ border: 1px dashed #58a6ff; border-radius: 6px; padding: 10px; text-align: center; font-size: 12px; color: #8b949e; }}
</style>
</head>
<body>
<header>
  <a href="{root_rel}index.html" style="color:#58a6ff;text-decoration:none;font-weight:bold;">GenAI Diffusion, Video, Reasoning &amp; Agents Mega-Explorer</a>
  <select onchange="switchVersion(this.value)">{version_options}</select>
  <span>{path}</span>
  <button onclick="toggleNotes()">Notes &amp; Multi-PDF Vault</button>
</header>
<div class="pills">{pills_html}</div>
<div class="workspace">
  <div class="code-pane">{code_html}</div>
  <aside id="notes-drawer">
    <strong>Dual-Key Encrypted Notes &amp; Multi-PDF Vault</strong>
    <small style="color:#8b949e;">Default / Master Recovery Key: <code>GATE_CS_MASTER_2026</code></small>
    <input type="password" id="note-pass" value="GATE_CS_MASTER_2026" placeholder="Password (or Master Recovery Key)">
    <select id="note-scope">
      <option value="file:{path}">File: {path}</option>
      <option value="mod:{module_dir}">Module: {module_dir}/</option>
    </select>
    <textarea id="note-text" placeholder="Write Diffusers DiT, ComfyUI VRAM offload, OpenCV SIMD, InsightFace, vLLM PagedAttention, Open-R1 GRPO, Unsloth Triton, or Agent loop notes..."></textarea>
    <div class="drop-zone">
      Add / Append PDFs or Diagrams:
      <input type="file" id="note-file" accept=".pdf,image/*" multiple style="margin-top:6px;width:100%;">
    </div>
    <div style="display:flex;gap:6px;">
      <button onclick="saveVault(false)" style="border-color:#3fb950;color:#3fb950;">Save / Append PDFs</button>
      <button onclick="loadVault()">Load / Decrypt</button>
    </div>
    <div id="attachments-list"></div>
  </aside>
</div>
<div id="xref-modal"></div>
<script src="{root_rel}{tag}/xref_index.js"></script>
<script>
const ROOT_REL = "{root_rel}";
const CUR_TAG = "{tag}";
const CUR_PATH = "{path}";
const MASTER_KEY = "GATE_CS_MASTER_2026";
let currentVaultState = {{ text: "", attachments: [] }};

function switchVersion(newTag) {{
  window.location.href = ROOT_REL + newTag + "/" + CUR_PATH + ".html";
}}

function showXref(sym) {{
  const data = window.XREF_INDEX && window.XREF_INDEX[sym];
  if (!data) return;
  const box = document.getElementById("xref-modal");
  let html = `<div style="display:flex;justify-content:space-between;"><strong>${{sym}}</strong><button onclick="this.parentElement.parentElement.style.display='none'">✕</button></div>`;
  html += `<div style="color:#3fb950;margin-top:6px;">Definitions (${{data.defs.length}})</div>`;
  data.defs.forEach(([f, l]) => {{
    html += `<div><a style="color:#58a6ff" href="${{ROOT_REL}}${{CUR_TAG}}/${{f}}.html#L${{l}}">${{f}}:${{l}}</a></div>`;
  }});
  html += `<div style="color:#d29922;margin-top:6px;">References (${{data.refs.length}})</div>`;
  data.refs.forEach(([f, l]) => {{
    html += `<div><a style="color:#c9d1d9" href="${{ROOT_REL}}${{CUR_TAG}}/${{f}}.html#L${{l}}">${{f}}:${{l}}</a></div>`;
  }});
  box.innerHTML = html;
  box.style.display = "block";
}}

function toggleNotes() {{
  const d = document.getElementById("notes-drawer");
  d.style.display = d.style.display === "none" ? "flex" : "none";
}}
function openDB() {{
  return new Promise((res, rej) => {{
    const req = indexedDB.open("GenAiDiffusionReasoningAgentsVault", 1);
    req.onupgradeneeded = () => req.result.createObjectStore("notes");
    req.onsuccess = () => res(req.result);
    req.onerror = () => rej(req.error);
  }});
}}

async function deriveKey(password, salt) {{
  const enc = new TextEncoder();
  const baseKey = await crypto.subtle.importKey("raw", enc.encode(password), "PBKDF2", false, ["deriveKey"]);
  return crypto.subtle.deriveKey(
    {{ name: "PBKDF2", salt, iterations: 100000, hash: "SHA-256" }},
    baseKey,
    {{ name: "AES-GCM", length: 256 }},
    false,
    ["encrypt", "decrypt"]
  );
}}

async function encryptWithPass(password, plainBytes) {{
  const salt = crypto.getRandomValues(new Uint8Array(16));
  const iv = crypto.getRandomValues(new Uint8Array(12));
  const key = await deriveKey(password, salt);
  const cipher = await crypto.subtle.encrypt({{ name: "AES-GCM", iv }}, key, plainBytes);
  return {{ salt: Array.from(salt), iv: Array.from(iv), cipher: Array.from(new Uint8Array(cipher)) }};
}}

async function decryptWithPass(password, slot) {{
  const key = await deriveKey(password, new Uint8Array(slot.salt));
  return crypto.subtle.decrypt({{ name: "AES-GCM", iv: new Uint8Array(slot.iv) }}, key, new Uint8Array(slot.cipher));
}}

function renderAttachments() {{
  const list = document.getElementById("attachments-list");
  list.innerHTML = "";
  currentVaultState.attachments.forEach((att, idx) => {{
    const blob = new Blob([new Uint8Array(att.bytes)], {{ type: att.type || "application/pdf" }});
    const url = URL.createObjectURL(blob);
    list.innerHTML += `<div style="display:flex;justify-content:space-between;align-items:center;margin-top:6px;background:#0d1117;padding:4px 8px;border-radius:4px;border:1px solid #30363d;">` +
      `<a style="color:#58a6ff;font-size:12px;overflow:hidden;text-overflow:ellipsis;" href="${{url}}" download="${{att.name}}" target="_blank">${{att.name}}</a>` +
      `<button style="padding:1px 6px;color:#ff7b72;font-size:11px;" onclick="removeAttachment(${{idx}})">✕</button></div>`;
  }});
}}

async function removeAttachment(idx) {{
  currentVaultState.attachments.splice(idx, 1);
  renderAttachments();
  await saveVault(true);
}}

async function saveVault(skipFileInput = false) {{
  const pass = document.getElementById("note-pass").value.trim() || MASTER_KEY;
  const scope = document.getElementById("note-scope").value;
  currentVaultState.text = document.getElementById("note-text").value;

  if (!skipFileInput) {{
    const fileInput = document.getElementById("note-file");
    for (const f of fileInput.files) {{
      const buf = await f.arrayBuffer();
      currentVaultState.attachments.push({{ name: f.name, type: f.type, addedAt: new Date().toISOString(), bytes: Array.from(new Uint8Array(buf)) }});
    }}
    fileInput.value = "";
  }}

  const plainBytes = new TextEncoder().encode(JSON.stringify(currentVaultState));
  const userSlot = await encryptWithPass(pass, plainBytes);
  const masterSlot = await encryptWithPass(MASTER_KEY, plainBytes);
  const db = await openDB();
  const tx = db.transaction("notes", "readwrite");
  tx.objectStore("notes").put({{ userSlot, masterSlot, savedAt: new Date().toISOString() }}, scope);
  renderAttachments();
  alert("Encrypted & saved locally (recoverable via your password OR Master Key)!");
}}

async function loadVault() {{
  const pass = document.getElementById("note-pass").value.trim() || MASTER_KEY;
  const scope = document.getElementById("note-scope").value;
  const db = await openDB();
  const tx = db.transaction("notes", "readonly");
  const req = tx.objectStore("notes").get(scope);
  req.onsuccess = async () => {{
    if (!req.result) {{
      currentVaultState = {{ text: "", attachments: [] }};
      renderAttachments();
      return alert("No saved notes or PDFs for this scope yet.");
    }}
    try {{
      let plain;
      if (req.result.userSlot) {{
        try {{
          plain = await decryptWithPass(pass, req.result.userSlot);
        }} catch (_) {{
          plain = await decryptWithPass(pass, req.result.masterSlot);
        }}
      }} else {{
        plain = await decryptWithPass(pass, req.result);
      }}
      currentVaultState = JSON.parse(new TextDecoder().decode(plain));
      document.getElementById("note-text").value = currentVaultState.text || "";
      renderAttachments();
    }} catch (e) {{
      alert("Wrong password. Tip: enter Master Recovery Key GATE_CS_MASTER_2026.");
    }}
  }};
}}
</script>
</body>
</html>
"""


def main():
    repos_root = pathlib.Path(sys.argv[1])
    out_dir = pathlib.Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)

    version_files = {}
    for v in VERSION_META:
        tag = v["tag"]
        print(f"Scanning {tag}...")
        version_files[tag] = scan_dir(repos_root / tag)

    prev_files = {}
    prev_family = None
    for v in VERSION_META:
        tag = v["tag"]
        family = tag.split("-")[0]
        files = version_files[tag]
        if not files:
            continue
        print(f"Indexing & rendering {tag}...")
        all_paths = set(files.keys())
        xref, tooltips = index_version(files)
        known = set(xref.keys())

        tag_dir = out_dir / tag
        tag_dir.mkdir(parents=True, exist_ok=True)
        (tag_dir / "xref_index.js").write_text("window.XREF_INDEX = " + json.dumps(xref) + ";", encoding="utf-8")

        for path, text in files.items():
            prev_text = prev_files.get(path) if family == prev_family else None
            added_lines = compute_added_lines(prev_text if prev_text != text else None, text)

            depth = len(pathlib.PurePosixPath(path).parts)
            root_rel = "../" * depth
            pills = []
            code_rows = []

            for idx, raw_line in enumerate(text.splitlines(), 1):
                m_def = BROAD_DEF_RE.match(raw_line)
                if m_def and len(pills) < 14:
                    sym_p = next((g for g in m_def.groups() if g), None)
                    if sym_p and sym_p not in IGNORE_WORDS:
                        pills.append(f'<a class="pill" href="#L{idx}">{html.escape(sym_p)}</a>')

                esc = html.escape(raw_line)
                imp_m = ANY_IMPORT_RE.match(raw_line)
                linked_import = False
                if imp_m:
                    raw_mod = imp_m.group(1) or imp_m.group(2)
                    mod_as_path = raw_mod.replace(".", "/")
                    target = next(
                        (cand for cand in all_paths if cand == raw_mod or cand.endswith(f"/{raw_mod}") or any(cand.endswith(f"/{mod_as_path}{ext}") for ext in VALID_EXTS)),
                        None
                    )
                    if target:
                        rel_href = os.path.relpath(f"{tag}/{target}.html", f"{tag}/{pathlib.PurePosixPath(path).parent}").replace("\\", "/")
                        esc_mod = html.escape(raw_mod)
                        rendered_line = esc.replace(esc_mod, f'<a class="inc" href="{rel_href}">{esc_mod}</a>', 1)
                        linked_import = True

                if not linked_import:
                    def repl(m):
                        w = m.group(1)
                        if w in CORE_PRIMITIVES:
                            return f'<span class="ipc" onclick="showXref(\'{w}\')">{w}</span>'
                        if w in known:
                            tip = html.escape(tooltips.get(w, ""), quote=True)
                            return f'<span class="sym" title="{tip}" onclick="showXref(\'{w}\')">{w}</span>'
                        return w
                    rendered_line = re.sub(r"\b([a-zA-Z_]\w{2,})\b", repl, esc)

                if ARCH_IFDEF_RE.match(raw_line):
                    cls = "line arch-hw"
                elif idx in added_lines:
                    cls = "line added"
                else:
                    cls = "line"
                code_rows.append(f'<div class="{cls}" id="L{idx}"><a class="lno" href="#L{idx}">{idx}</a><span>{rendered_line}</span></div>')

            ver_opts = "".join(f'<option value="{ver}" {"selected" if ver == tag else ""}>{ver}</option>' for ver in VERSIONS if version_files.get(ver))
            mod_dir = str(pathlib.PurePosixPath(path).parent)
            out_file = tag_dir / f"{path}.html"
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text(
                HTML_TEMPLATE.format(
                    tag=tag, path=path, root_rel=root_rel, version_options=ver_opts,
                    pills_html="".join(pills), code_html="\n".join(code_rows), module_dir=mod_dir
                ),
                encoding="utf-8"
            )
        prev_files = files
        prev_family = family

        quick_links = "".join(
            f'<li><a href="{sf}.html" style="color:#58a6ff;">{sf}</a></li>'
            for sf in v["start_files"] if sf in all_paths
        )
        file_list = "".join(f'<li><a href="{p}.html" style="color:#c9d1d9;">{p}</a></li>' for p in sorted(files))
        (out_dir / tag / "index.html").write_text(
            f'<body style="background:#0d1117;color:#c9d1d9;font-family:monospace;padding:20px;">'
            f'<p><a href="../index.html" style="color:#58a6ff;">&larr; All GenAI Diffusion, Video, Reasoning &amp; Agents Milestones</a></p>'
            f'<h2>{tag} — {v["era"]}</h2>'
            f'<p style="color:#8b949e;">{v["notes"]}</p>'
            f'<h3 style="color:#3fb950;">Start Here</h3><ul>{quick_links}</ul>'
            f'<h3>All Indexed Files ({len(files)})</h3><ul>{file_list}</ul></body>',
            encoding="utf-8"
        )

    rows = []
    for v in VERSION_META:
        tag = v["tag"]
        count = len(version_files[tag])
        if not count:
            continue
        start_html = "<br>".join(
            f'<a href="{tag}/{sf}.html" style="color:#79c0ff;font-size:12px;">{pathlib.PurePosixPath(sf).name}</a>'
            for sf in v["start_files"] if sf in version_files[tag]
        )
        rows.append(
            f'<tr style="border-bottom:1px solid #30363d;">'
            f'<td style="padding:12px;"><a href="{tag}/index.html" style="color:#58a6ff;font-weight:bold;">{tag}</a></td>'
            f'<td style="padding:12px;color:#3fb950;">{v["era"]}</td>'
            f'<td style="padding:12px;">{v["repo_label"]}</td>'
            f'<td style="padding:12px;">{count} files</td>'
            f'<td style="padding:12px;">{start_html}</td>'
            f'<td style="padding:12px;color:#8b949e;font-family:sans-serif;">{v["notes"]}</td>'
            f'</tr>'
        )

    hw_rows = "".join(
        f'<tr style="border-bottom:1px solid #30363d;">'
        f'<td style="padding:10px;"><a href="{htag}/{hp}.html" style="color:#ff7b72;">{htag}/{hp}</a></td>'
        f'<td style="padding:10px;color:#d29922;">{desc}</td>'
        f'</tr>'
        for htag, hp, desc in MACHINE_HOTSPOTS if hp in version_files.get(htag, {})
    )

    front_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>GenAI Diffusion, Video, Reasoning &amp; Agents Mega-Explorer (36 Milestones)</title>
<style>
  body {{ background: #0d1117; color: #c9d1d9; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; padding: 32px; max-width: 1260px; margin: auto; }}
  h1, h2 {{ color: #f0f6fc; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 16px; background: #161b22; border: 1px solid #30363d; border-radius: 8px; overflow: hidden; }}
  th {{ text-align: left; padding: 12px; background: #21262d; color: #f0f6fc; border-bottom: 1px solid #30363d; }}
</style>
</head>
<body>
  <h1>GenAI Diffusion, Video, Reasoning &amp; Agents Mega-Explorer (36 Milestones)</h1>
  <p style="color:#8b949e;font-family:sans-serif;line-height:1.6;">
    Traces 36 architectural milestones across <strong>HuggingFace Diffusers</strong> (DDPM &rarr; ControlNet &rarr; SDXL &rarr; Flux DiT &rarr; Video), <strong>ComfyUI</strong>, <strong>OpenCV</strong> (cv::Mat &rarr; UMat &rarr; Universal SIMD Intrinsics), <strong>InsightFace &amp; Real-ESRGAN</strong>, <strong>vLLM</strong> (PagedAttention &rarr; V1 EngineCore), <strong>Open-R1 GRPO &amp; Unsloth Triton Kernels</strong>, and <strong>LangGraph, AutoGen &amp; OpenHands Agents</strong>.
  </p>
  <table>
    <thead>
      <tr>
        <th>Milestone</th>
        <th>Architectural Era</th>
        <th>Repository</th>
        <th>Indexed Files</th>
        <th>Start Here</th>
        <th>Key Breakthroughs</th>
      </tr>
    </thead>
    <tbody>{"".join(rows)}</tbody>
  </table>

  <h2 style="margin-top:32px;color:#ff7b72;">DiT Flow-Matching, VRAM Offload, SIMD Intrinsics, PagedAttention, Triton &amp; Agent Hotspots</h2>
  <table>
    <thead>
      <tr><th>Engine / Hardware Boundary File</th><th>Architectural Role</th></tr>
    </thead>
    <tbody>{hw_rows}</tbody>
  </table>
</body>
</html>"""
    (out_dir / "index.html").write_text(front_html, encoding="utf-8")


if __name__ == "__main__":
    main()

