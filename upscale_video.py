#!/usr/bin/env python3
"""
Video Upscaler GUI - 240p/360p to 1080p
Otomatik denoise ve tile mode ayarı ile Windows GUI uygulaması

Requirements (requirements.txt):
# --------------------------------
# opencv-python>=4.8.0
# torch>=2.0.0
# torchvision>=0.15.0
# gfpgan>=1.3.8
# realesrgan>=0.3.0
# tqdm>=4.65.0
# numpy>=1.24.0
# basicsr>=1.4.2
# facexlib>=0.3.0
# --------------------------------

Kurulum:
    pip install opencv-python torch torchvision gfpgan realesrgan tqdm numpy basicsr facexlib

AMD GPU için PyTorch ROCm:
    pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm5.6
"""

import os
import sys
import cv2
import subprocess
import tempfile
import shutil
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
from typing import Optional, Tuple
from dataclasses import dataclass

import numpy as np
import torch

# Real-ESRGAN imports
from realesrgan import RealESRGANer
from basicsr.archs.rrdbnet_arch import RRDBNet

# GFPGAN imports
from gfpgan import GFPGANer

# ============================================================================
# FFmpeg PATH - Otomatik Algılama
# ============================================================================

def get_ffmpeg_paths():
    """FFmpeg ve FFprobe yollarını bul."""
    # 1. imageio-ffmpeg paketinden al (en güvenilir)
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        # ffprobe genelde aynı dizinde olur
        ffprobe = ffmpeg.replace('ffmpeg.exe', 'ffprobe.exe').replace('ffmpeg', 'ffprobe')
        if os.path.exists(ffmpeg):
            return ffmpeg, ffprobe
    except ImportError:
        pass
    
    # 2. Sistem PATH'inde ara
    import shutil
    ffmpeg = shutil.which('ffmpeg')
    ffprobe = shutil.which('ffprobe')
    if ffmpeg:
        return ffmpeg, ffprobe or 'ffprobe'
    
    # 3. Yaygın konumları dene
    common_paths = [
        r"C:\ffmpeg\bin\ffmpeg.exe",
        r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
        r"C:\ffmpeg-8.0.1\ffmpeg-8.0.1\bin\ffmpeg.exe",
    ]
    for path in common_paths:
        if os.path.exists(path):
            return path, path.replace('ffmpeg.exe', 'ffprobe.exe')
    
    return None, None

FFMPEG_PATH, FFPROBE_PATH = get_ffmpeg_paths()

# ============================================================================
# CONFIGURATION
# ============================================================================

# Çözünürlük seçenekleri - 720p düşük çözünürlüklü videolar için daha temiz sonuç verir
RESOLUTION_OPTIONS = {
    "720p (Önerilen)": (1280, 720),
    "1080p": (1920, 1080),
    "480p (Hızlı)": (854, 480)
}
DEFAULT_RESOLUTION = "720p (Önerilen)"

TARGET_RESOLUTION = RESOLUTION_OPTIONS[DEFAULT_RESOLUTION]
UPSCALE_FACTOR = 4
TILE_PAD = 10
PRE_PAD = 0

# Output settings
OUTPUT_CODEC = "libx264"
OUTPUT_PRESET = "slow"
OUTPUT_CRF = 18

# GFPGAN settings
GFPGAN_UPSCALE = 2
GFPGAN_ONLY_CENTER_FACE = False
GFPGAN_ALIGNED = False


# ============================================================================
# AUTO SETTINGS - AMD RX 5700 (8GB VRAM) için optimize
# ============================================================================

@dataclass
class VideoInfo:
    """Video bilgilerini tutan class"""
    width: int
    height: int
    fps: float
    total_frames: int
    duration: float
    has_audio: bool


def get_auto_settings(video_info: VideoInfo) -> Tuple[int, float]:
    """
    Video çözünürlüğüne göre otomatik tile size ve denoise ayarla.
    AMD RX 5700 (8GB VRAM) için optimize edildi.
    
    Returns:
        (tile_size, denoise_strength)
    """
    pixels = video_info.width * video_info.height
    
    # Tile Size Ayarı (VRAM'e göre)
    # 8GB VRAM ile:
    # - 240p (426x240 = ~100K pixels): tile gereksiz
    # - 360p (640x360 = ~230K pixels): tile gereksiz
    # - 480p (854x480 = ~410K pixels): 512 tile
    # - 720p+ : 256 tile
    
    if pixels <= 250000:  # 240p-360p
        tile_size = 0  # Tile gereksiz
    elif pixels <= 500000:  # 480p
        tile_size = 512
    else:  # 720p+
        tile_size = 256
    
    # Denoise Ayarı (çözünürlüğe göre)
    # Düşük çözünürlüklü videolar genelde daha grenli
    if video_info.height <= 240:
        denoise_strength = 0.7  # 240p çok grenli olabilir
    elif video_info.height <= 360:
        denoise_strength = 0.5  # 360p orta seviye
    elif video_info.height <= 480:
        denoise_strength = 0.3  # 480p daha az
    else:
        denoise_strength = 0.2  # HD+ az denoise
    
    return tile_size, denoise_strength


def get_video_info(video_path: str) -> VideoInfo:
    """OpenCV ile video bilgilerini al (ffprobe gerektirmez)."""
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise ValueError(f"Video açılamadı: {video_path}")
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0
    
    cap.release()
    
    # Ses kontrolü - ffmpeg ile (varsa)
    has_audio = False
    if FFMPEG_PATH and os.path.exists(FFMPEG_PATH):
        try:
            cmd = [FFMPEG_PATH, "-i", video_path, "-hide_banner"]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
            # ffmpeg stderr'a yazar
            has_audio = "Audio:" in result.stderr or "audio" in result.stderr.lower()
        except Exception:
            has_audio = True  # Varsayılan olarak ses var kabul et
    else:
        has_audio = True  # FFmpeg yoksa varsayılan olarak ses var
    
    return VideoInfo(
        width=width,
        height=height,
        fps=fps,
        total_frames=total_frames,
        duration=duration,
        has_audio=has_audio
    )


# ============================================================================
# MODEL MANAGEMENT
# ============================================================================

def get_model_paths() -> Tuple[str, str]:
    """Model dosyalarını indir veya mevcut olanları kullan."""
    model_dir = Path.home() / ".cache" / "upscale_models"
    model_dir.mkdir(parents=True, exist_ok=True)
    
    realesrgan_model = model_dir / "RealESRGAN_x4plus.pth"
    gfpgan_model = model_dir / "GFPGANv1.4.pth"
    
    if not realesrgan_model.exists():
        url = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
        download_file(url, str(realesrgan_model))
    
    if not gfpgan_model.exists():
        url = "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth"
        download_file(url, str(gfpgan_model))
    
    return str(realesrgan_model), str(gfpgan_model)


def download_file(url: str, destination: str) -> None:
    """URL'den dosya indir."""
    import urllib.request
    urllib.request.urlretrieve(url, destination)


# ============================================================================
# VIDEO UPSCALER CLASS
# ============================================================================

class VideoUpscaler:
    """Video upscaling engine."""
    
    def __init__(
        self,
        realesrgan_model_path: str,
        gfpgan_model_path: str,
        tile_size: int = 0,
        denoise_strength: float = 0.5,
        target_resolution: Tuple[int, int] = (1280, 720),
        progress_callback=None,
        status_callback=None
    ):
        self.progress_callback = progress_callback
        self.status_callback = status_callback
        self.cancelled = False
        self.target_resolution = target_resolution
        
        # Gelişmiş GPU Algılama (NVIDIA CUDA, AMD ROCm/DirectML, CPU)
        self.device, device_name = self._detect_device()
        self._update_status(f"Cihaz: {device_name}")
        
        # Load Real-ESRGAN
        self._update_status("Real-ESRGAN modeli yükleniyor...")
        model = RRDBNet(
            num_in_ch=3, num_out_ch=3, num_feat=64,
            num_block=23, num_grow_ch=32, scale=UPSCALE_FACTOR
        )
        
        self.realesrgan = RealESRGANer(
            scale=UPSCALE_FACTOR,
            model_path=realesrgan_model_path,
            dni_weight=denoise_strength,
            model=model,
            tile=tile_size,
            tile_pad=TILE_PAD,
            pre_pad=PRE_PAD,
            half=True if self.device == 'cuda' else False,
            device=self.device
        )
        
        # Load GFPGAN
        self._update_status("GFPGAN modeli yükleniyor...")
        self.gfpgan = GFPGANer(
            model_path=gfpgan_model_path,
            upscale=GFPGAN_UPSCALE,
            arch='clean',
            channel_multiplier=2,
            bg_upsampler=self.realesrgan,
            device=self.device
        )
        
        self._update_status("Modeller hazır!")
    
    def _detect_device(self) -> Tuple[str, str]:
        """
        Gelişmiş GPU algılama.
        AMD RX 5700 için ROCm veya DirectML desteği.
        
        Returns:
            (device_string, human_readable_name)
        """
        # 1. NVIDIA CUDA veya AMD ROCm (HIP) kontrolü
        if torch.cuda.is_available():
            try:
                gpu_name = torch.cuda.get_device_name(0)
                vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                
                # AMD mi NVIDIA mi?
                if "AMD" in gpu_name or "Radeon" in gpu_name:
                    return 'cuda', f"AMD GPU: {gpu_name} ({vram_gb:.1f}GB) [ROCm/HIP]"
                else:
                    return 'cuda', f"NVIDIA: {gpu_name} ({vram_gb:.1f}GB) [CUDA]"
            except Exception:
                return 'cuda', "GPU (CUDA/ROCm)"
        
        # 2. DirectML desteği kontrolü (Windows AMD için alternatif)
        try:
            import torch_directml
            dml_device = torch_directml.device()
            return str(dml_device), "AMD GPU [DirectML]"
        except ImportError:
            pass
        except Exception:
            pass
        
        # 3. CPU fallback
        import platform
        cpu_name = platform.processor() or "CPU"
        return 'cpu', f"CPU: {cpu_name[:30]}... (⚠️ Yavaş olacak)"
    
    def _update_status(self, message: str):
        if self.status_callback:
            self.status_callback(message)
    
    def _update_progress(self, current: int, total: int):
        if self.progress_callback:
            self.progress_callback(current, total)
    
    def detect_faces(self, frame: np.ndarray) -> bool:
        """Frame'de yüz tespit et."""
        try:
            self.gfpgan.face_helper.clean_all()
            self.gfpgan.face_helper.read_image(frame)
            self.gfpgan.face_helper.get_face_landmarks_5(
                only_center_face=False, resize=640, eye_dist_threshold=5
            )
            return len(self.gfpgan.face_helper.all_landmarks_5) > 0
        except:
            return False
    
    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """Tek frame'i işle."""
        has_faces = self.detect_faces(frame)
        
        if has_faces:
            try:
                _, _, output = self.gfpgan.enhance(
                    frame, has_aligned=GFPGAN_ALIGNED,
                    only_center_face=GFPGAN_ONLY_CENTER_FACE, paste_back=True
                )
            except:
                output, _ = self.realesrgan.enhance(frame, outscale=UPSCALE_FACTOR)
        else:
            output, _ = self.realesrgan.enhance(frame, outscale=UPSCALE_FACTOR)
        
        # Target resolution'a resize
        h, w = output.shape[:2]
        if w != self.target_resolution[0] or h != self.target_resolution[1]:
            output = cv2.resize(output, self.target_resolution, interpolation=cv2.INTER_LANCZOS4)
        
        return output
    
    def upscale_video(self, input_path: str, output_path: str) -> bool:
        """Ana upscale fonksiyonu."""
        try:
            self._update_status("Video bilgileri okunuyor...")
            video_info = get_video_info(input_path)
            
            with tempfile.TemporaryDirectory() as temp_dir:
                frames_input = os.path.join(temp_dir, "frames_input")
                frames_output = os.path.join(temp_dir, "frames_output")
                os.makedirs(frames_input)
                os.makedirs(frames_output)
                
                # Extract frames
                self._update_status("Frame'ler çıkarılıyor...")
                cap = cv2.VideoCapture(input_path)
                frame_idx = 0
                
                while True:
                    if self.cancelled:
                        return False
                    
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    cv2.imwrite(os.path.join(frames_input, f"frame_{frame_idx:08d}.png"), frame)
                    frame_idx += 1
                    self._update_progress(frame_idx, video_info.total_frames * 2)
                
                cap.release()
                total_frames = frame_idx
                
                # Process frames
                self._update_status("Frame'ler işleniyor (Real-ESRGAN + GFPGAN)...")
                frame_files = sorted([f for f in os.listdir(frames_input) if f.endswith('.png')])
                
                for i, frame_file in enumerate(frame_files):
                    if self.cancelled:
                        return False
                    
                    input_frame_path = os.path.join(frames_input, frame_file)
                    output_frame_path = os.path.join(frames_output, frame_file)
                    
                    frame = cv2.imread(input_frame_path)
                    processed = self.process_frame(frame)
                    cv2.imwrite(output_frame_path, processed)
                    
                    self._update_progress(total_frames + i + 1, total_frames * 2)
                    self._update_status(f"İşleniyor: {i+1}/{total_frames}")
                
                # Reassemble video
                self._update_status("Video birleştiriliyor...")
                self._reassemble_video(frames_output, input_path, output_path, video_info)
            
            self._update_status("Tamamlandı!")
            return True
            
        except Exception as e:
            self._update_status(f"Hata: {str(e)}")
            return False
    
    def _reassemble_video(self, frames_dir: str, original_video: str, output_path: str, video_info: VideoInfo):
        """FFmpeg ile video oluştur."""
        temp_video = output_path.replace('.mp4', '_temp.mp4')
        frames_pattern = os.path.join(frames_dir, "frame_%08d.png")
        
        # Video oluştur
        cmd = [
            FFMPEG_PATH, "-y",
            "-framerate", str(video_info.fps),
            "-i", frames_pattern,
            "-c:v", OUTPUT_CODEC,
            "-preset", OUTPUT_PRESET,
            "-crf", str(OUTPUT_CRF),
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            temp_video
        ]
        subprocess.run(cmd, capture_output=True)
        
        # Ses ekle
        if video_info.has_audio:
            cmd_merge = [
                FFMPEG_PATH, "-y",
                "-i", temp_video,
                "-i", original_video,
                "-c:v", "copy",
                "-c:a", "aac",
                "-b:a", "192k",
                "-map", "0:v:0",
                "-map", "1:a:0?",
                "-shortest",
                output_path
            ]
            subprocess.run(cmd_merge, capture_output=True)
            os.remove(temp_video)
        else:
            shutil.move(temp_video, output_path)


# ============================================================================
# GUI APPLICATION
# ============================================================================

class UpscalerApp:
    """Ana GUI uygulaması."""
    
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("🎬 Video Upscaler")
        self.root.geometry("600x550")
        self.root.resizable(False, False)
        
        # Dark theme colors
        self.bg_color = "#1a1a2e"
        self.fg_color = "#eaeaea"
        self.accent_color = "#e94560"
        self.secondary_color = "#16213e"
        self.success_color = "#4ecca3"
        
        self.root.configure(bg=self.bg_color)
        
        self.input_path = tk.StringVar()
        self.output_path = tk.StringVar()
        self.status_text = tk.StringVar(value="Video seçin ve başlatın")
        self.video_info_text = tk.StringVar(value="")
        self.settings_text = tk.StringVar(value="")
        self.selected_resolution = tk.StringVar(value=DEFAULT_RESOLUTION)
        
        self.upscaler = None
        self.processing = False
        
        self._create_widgets()
        self._check_requirements()
    
    def _create_widgets(self):
        """GUI widget'larını oluştur."""
        # Title
        title = tk.Label(
            self.root, text="🎬 Video Upscaler",
            font=("Segoe UI", 24, "bold"),
            bg=self.bg_color, fg=self.accent_color
        )
        title.pack(pady=20)
        
        subtitle = tk.Label(
            self.root, text="Düşük çözünürlüklü videoları HD'ye yükselt (Real-ESRGAN + GFPGAN)",
            font=("Segoe UI", 10),
            bg=self.bg_color, fg=self.fg_color
        )
        subtitle.pack()
        
        # Resolution selector
        res_frame = tk.Frame(self.root, bg=self.bg_color)
        res_frame.pack(pady=10)
        
        tk.Label(
            res_frame, text="🎯 Hedef Çözünürlük:",
            font=("Segoe UI", 10, "bold"),
            bg=self.bg_color, fg=self.fg_color
        ).pack(side="left", padx=(0, 10))
        
        self.res_dropdown = ttk.Combobox(
            res_frame, textvariable=self.selected_resolution,
            values=list(RESOLUTION_OPTIONS.keys()),
            state="readonly", width=20,
            font=("Segoe UI", 10)
        )
        self.res_dropdown.pack(side="left")
        self.res_dropdown.bind("<<ComboboxSelected>>", self._on_resolution_change)
        
        # Input section
        input_frame = tk.Frame(self.root, bg=self.bg_color)
        input_frame.pack(fill="x", padx=40, pady=20)
        
        tk.Label(
            input_frame, text="📁 Video Dosyası:",
            font=("Segoe UI", 10, "bold"),
            bg=self.bg_color, fg=self.fg_color
        ).pack(anchor="w")
        
        btn_frame = tk.Frame(input_frame, bg=self.bg_color)
        btn_frame.pack(fill="x", pady=5)
        
        self.path_entry = tk.Entry(
            btn_frame, textvariable=self.input_path,
            font=("Segoe UI", 10),
            bg=self.secondary_color, fg=self.fg_color,
            insertbackground=self.fg_color
        )
        self.path_entry.pack(side="left", fill="x", expand=True)
        
        self.browse_btn = tk.Button(
            btn_frame, text="Gözat",
            font=("Segoe UI", 10, "bold"),
            bg=self.accent_color, fg="white",
            activebackground="#c73e54",
            cursor="hand2",
            command=self._browse_file
        )
        self.browse_btn.pack(side="right", padx=(10, 0))
        
        # Video info display
        self.info_label = tk.Label(
            self.root, textvariable=self.video_info_text,
            font=("Consolas", 9),
            bg=self.secondary_color, fg=self.success_color,
            justify="left", anchor="w", padx=10, pady=5
        )
        self.info_label.pack(fill="x", padx=40)
        
        # Auto settings display
        self.settings_label = tk.Label(
            self.root, textvariable=self.settings_text,
            font=("Consolas", 9),
            bg=self.secondary_color, fg="#ffd700",
            justify="left", anchor="w", padx=10, pady=5
        )
        self.settings_label.pack(fill="x", padx=40, pady=(5, 0))
        
        # Progress section
        progress_frame = tk.Frame(self.root, bg=self.bg_color)
        progress_frame.pack(fill="x", padx=40, pady=20)
        
        self.progress_bar = ttk.Progressbar(
            progress_frame, mode="determinate", length=520
        )
        self.progress_bar.pack(fill="x")
        
        self.progress_label = tk.Label(
            progress_frame, text="0%",
            font=("Segoe UI", 10, "bold"),
            bg=self.bg_color, fg=self.fg_color
        )
        self.progress_label.pack(pady=5)
        
        # Status
        self.status_label = tk.Label(
            self.root, textvariable=self.status_text,
            font=("Segoe UI", 10),
            bg=self.bg_color, fg=self.fg_color
        )
        self.status_label.pack()
        
        # Buttons
        btn_container = tk.Frame(self.root, bg=self.bg_color)
        btn_container.pack(pady=30)
        
        self.start_btn = tk.Button(
            btn_container, text="▶️ BAŞLAT",
            font=("Segoe UI", 14, "bold"),
            bg=self.success_color, fg="#1a1a2e",
            activebackground="#3db88f",
            cursor="hand2",
            width=15, height=2,
            command=self._start_processing
        )
        self.start_btn.pack(side="left", padx=10)
        
        self.cancel_btn = tk.Button(
            btn_container, text="❌ İPTAL",
            font=("Segoe UI", 14, "bold"),
            bg="#ff6b6b", fg="white",
            activebackground="#ee5a5a",
            cursor="hand2",
            width=15, height=2,
            state="disabled",
            command=self._cancel_processing
        )
        self.cancel_btn.pack(side="left", padx=10)
        
        # AMD Badge
        amd_label = tk.Label(
            self.root, text="⚡ AMD RX 5700 (8GB) için optimize edildi",
            font=("Segoe UI", 9),
            bg=self.bg_color, fg="#ed1c24"
        )
        amd_label.pack(side="bottom", pady=10)
    
    def _check_requirements(self):
        """Gereksinimleri kontrol et."""
        if not FFMPEG_PATH or not os.path.exists(FFMPEG_PATH):
            messagebox.showwarning(
                "FFmpeg Yolu",
                "FFmpeg otomatik algılandı.\n\n"
                "Eğer video birleştirme sorunu yaşarsanız:\n"
                "pip install imageio-ffmpeg\n\n"
                f"Mevcut yol: {FFMPEG_PATH or 'Bulunamadı'}"
            )
    
    def _browse_file(self):
        """Dosya seçme dialog'u."""
        file_path = filedialog.askopenfilename(
            title="Video Seçin",
            filetypes=[
                ("Video Dosyaları", "*.mp4 *.avi *.mkv *.mov *.wmv *.flv *.webm"),
                ("Tüm Dosyalar", "*.*")
            ]
        )
        
        if file_path:
            self.input_path.set(file_path)
            self._analyze_video(file_path)
    
    def _analyze_video(self, path: str):
        """Video'yu analiz et ve ayarları göster."""
        try:
            info = get_video_info(path)
            
            self.video_info_text.set(
                f"📊 Çözünürlük: {info.width}x{info.height} | "
                f"FPS: {info.fps:.1f} | "
                f"Süre: {info.duration:.1f}s | "
                f"Frame: {info.total_frames}"
            )
            
            tile_size, denoise = get_auto_settings(info)
            tile_text = "Kapalı" if tile_size == 0 else f"{tile_size}px"
            
            res_name = self.selected_resolution.get().split()[0]  # "720p", "1080p", "480p"
            target_res = RESOLUTION_OPTIONS[self.selected_resolution.get()]
            
            self.settings_text.set(
                f"⚙️ Otomatik Ayarlar → Tile: {tile_text} | "
                f"Denoise: {denoise:.0%} | "
                f"Hedef: {target_res[0]}x{target_res[1]}"
            )
            
            # Output path oluştur
            base = os.path.splitext(path)[0]
            self.output_path.set(f"{base}_{res_name}.mp4")
            
        except Exception as e:
            self.video_info_text.set(f"❌ Video okunamadı: {str(e)}")
    
    def _on_resolution_change(self, event=None):
        """Çözünürlük değiştiğinde output path ve ayarları güncelle."""
        if self.input_path.get():
            self._analyze_video(self.input_path.get())
    
    def _start_processing(self):
        """İşlemi başlat."""
        if not self.input_path.get():
            messagebox.showwarning("Uyarı", "Lütfen bir video seçin!")
            return
        
        if not os.path.exists(self.input_path.get()):
            messagebox.showerror("Hata", "Video dosyası bulunamadı!")
            return
        
        self.processing = True
        self.start_btn.configure(state="disabled")
        self.cancel_btn.configure(state="normal")
        self.browse_btn.configure(state="disabled")
        
        # Thread'de çalıştır
        thread = threading.Thread(target=self._process_video, daemon=True)
        thread.start()
    
    def _process_video(self):
        """Video işleme (ayrı thread'de)."""
        try:
            # Video bilgilerini al
            info = get_video_info(self.input_path.get())
            tile_size, denoise = get_auto_settings(info)
            
            # Model yollarını al
            self._update_status("Modeller kontrol ediliyor...")
            realesrgan_model, gfpgan_model = get_model_paths()
            
            # Seçilen çözünürlüğü al
            target_res = RESOLUTION_OPTIONS[self.selected_resolution.get()]
            
            # Upscaler oluştur
            self.upscaler = VideoUpscaler(
                realesrgan_model_path=realesrgan_model,
                gfpgan_model_path=gfpgan_model,
                tile_size=tile_size,
                denoise_strength=denoise,
                target_resolution=target_res,
                progress_callback=self._update_progress,
                status_callback=self._update_status
            )
            
            # İşle
            success = self.upscaler.upscale_video(
                self.input_path.get(),
                self.output_path.get()
            )
            
            if success:
                self.root.after(0, lambda: messagebox.showinfo(
                    "Tamamlandı! ✅",
                    f"Video başarıyla oluşturuldu:\n{self.output_path.get()}"
                ))
            
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Hata", str(e)))
        
        finally:
            self.root.after(0, self._reset_ui)
    
    def _cancel_processing(self):
        """İşlemi iptal et."""
        if self.upscaler:
            self.upscaler.cancelled = True
        self._update_status("İptal ediliyor...")
    
    def _update_progress(self, current: int, total: int):
        """Progress bar güncelle."""
        percent = (current / total) * 100 if total > 0 else 0
        self.root.after(0, lambda: self._set_progress(percent))
    
    def _set_progress(self, percent: float):
        self.progress_bar["value"] = percent
        self.progress_label.configure(text=f"{percent:.1f}%")
    
    def _update_status(self, message: str):
        """Status mesajı güncelle."""
        self.root.after(0, lambda: self.status_text.set(message))
    
    def _reset_ui(self):
        """UI'ı sıfırla."""
        self.processing = False
        self.start_btn.configure(state="normal")
        self.cancel_btn.configure(state="disabled")
        self.browse_btn.configure(state="normal")
    
    def run(self):
        """Uygulamayı başlat."""
        self.root.mainloop()


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    app = UpscalerApp()
    app.run()
