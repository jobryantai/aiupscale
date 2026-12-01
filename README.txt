AI VIDEO UPSCALING PIPELINE (/mnt/c/aiupscale)
==============================================

1. STORAGE & DRIVE ARCHITECTURE
-------------------------------
- Windows Host Path:      C:\aiupscale\
  NTFS storage on the Windows host; accessible via File Explorer and Windows apps.

- WSL2 Mount Path:        /mnt/c/aiupscale/
  Mounted inside WSL2 Ubuntu where bash scripts, Python, and ffmpeg run.
  Note: Cross-OS NTFS writes for large PNG frame sets benefit from parallel
  saving (SAVE_WORKERS, default 8).

- Virtual Environment:    /mnt/c/aiupscale/venv_rbvsr/
  Python 3.10 environment with PyTorch (CUDA), RealBasicVSR dependencies,
  and helper tools.


2. FOLDER & DIRECTORY STRUCTURE
-------------------------------
/mnt/c/aiupscale/
|-- inputfile/
|   |-- DASD-398.mp4                  Source video files (.mp4, .mov, .avi)
|
|-- workspaces/
|   |-- inputframes/
|   |   |-- <VIDEO_NAME>/             Extracted raw PNG frames (%08d.png)
|   |       |-- .extraction_complete  Marker file so extraction is skipped on resume
|   |-- outputframes/
|       |-- <VIDEO_NAME>/             Upscaled 2560x1440 PNG frames (%08d.png)
|
|-- outputfile/
|   |-- <VIDEO_NAME>_upscaled.mp4     Full-length upscaled MP4 (H.264 NVENC + audio)
|   |-- <VIDEO_NAME>_test_<N>f.mp4    Short test encode when TEST_FRAMES=<N> is set
|
|-- RealBasicVSR/                     RealBasicVSR model code and inference modules
|-- Real-ESRGAN_backup/               Previous Real-ESRGAN reference directory
|-- venv_rbvsr/                       Python 3.10 virtual environment
|
|-- rbvsr_pipeline.sh                 Main pipeline: extract -> upscale -> NVENC stitch
|-- upscale_RBVSR_cuda.py             CUDA inference script (bfloat16, resume support)
|-- activate_rbvsr.sh                 Helper to activate venv_rbvsr
|-- test_rbvsr.py                     Standalone RealBasicVSR/CUDA check
|-- run_pipeline.sh                   Legacy Real-ESRGAN pipeline script
|-- README.txt                        This documentation file


3. PIPELINE STAGES (rbvsr_pipeline.sh)
--------------------------------------
1. Input discovery:
   Finds the first .mp4, .mov, or .avi file in inputfile/ and uses its base
   name as <VIDEO_NAME>.

2. Frame extraction:
   Extracts PNG frames into workspaces/inputframes/<VIDEO_NAME>/ unless
   .extraction_complete already exists.

3. RealBasicVSR upscaling:
   Runs upscale_RBVSR_cuda.py with venv_rbvsr Python; skips frames already
   present in workspaces/outputframes/<VIDEO_NAME>/.

4. MP4 stitching:
   Probes source frame rate via ffprobe (fallback 30000/1001), encodes video
   with h264_nvenc (-preset p5 -rc vbr -cq 23 -b:v 0 -pix_fmt yuv420p),
   copies source audio (-c:a copy), and sets -movflags +faststart.


4. KEY ENVIRONMENT VARIABLES
----------------------------
- MAX_SEQ_LEN   (default: 16)   Temporal sequence length per inference chunk
- SAVE_WORKERS  (default: 8)    Worker threads writing upscaled PNGs
- CHUNK_TIMING  (default: 1)    Log chunk timing details (1 = enabled)
- TEST_FRAMES   (default: none) Encode first N frames to *_test_<N>f.mp4
- FORCE_STITCH  (default: 0)    Set to 1 to re-stitch even if output exists


5. GIT BRANCHES
---------------
- main          Original repository baseline
- development   Active pipeline changes and testing
- production    Release branch created from validated development commits
