#!/usr/bin/env python3
from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

try:
    from rich import box
    from rich.console import Console
    from rich.panel import Panel
    from rich.prompt import Confirm, Prompt
    from rich.table import Table
    from rich.text import Text
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "rich"])
    from rich import box
    from rich.console import Console
    from rich.panel import Panel
    from rich.prompt import Confirm, Prompt
    from rich.table import Table
    from rich.text import Text

console = Console()

APP_DIR = Path(__file__).resolve().parent
CONFIG_FILE = APP_DIR / "f5_studio_config.json"
DEFAULT_OUTPUT_DIR = APP_DIR / "f5_outputs"

DEFAULT_CONFIG = {
    "last_ref_audio": "",
    "last_ref_text": "",
    "last_model": "F5TTS_v1_Base",
    "output_dir": str(DEFAULT_OUTPUT_DIR),
    "gradio_port": "7860",
}


def load_config() -> dict:
    if CONFIG_FILE.exists():
        try:
            data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            merged = DEFAULT_CONFIG.copy()
            merged.update(data)
            return merged
        except Exception:
            return DEFAULT_CONFIG.copy()
    return DEFAULT_CONFIG.copy()


def save_config(cfg: dict) -> None:
    try:
        CONFIG_FILE.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception as e:
        console.print(f"[yellow]Failed to save config: {e}[/yellow]")


def check_cmd(cmd: str) -> bool:
    return shutil.which(cmd) is not None


def get_pkg_version(pkg: str) -> tuple[bool, str]:
    try:
        return True, importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
        return False, "Not installed"
    except Exception:
        return False, "Error"


def get_free_disk_gb(path: Path) -> float:
    try:
        return shutil.disk_usage(path).free / (1024 ** 3)
    except Exception:
        return 0.0


def is_in_venv() -> tuple[bool, str]:
    if os.environ.get("CONDA_DEFAULT_ENV"):
        return True, f"Conda ({os.environ['CONDA_DEFAULT_ENV']})"
    if sys.prefix != sys.base_prefix:
        return True, f"venv ({Path(sys.prefix).name})"
    return False, "Global Python"


def detect_hardware() -> dict:
    system = platform.system()
    machine = platform.machine()
    info = {
        "os": system,
        "arch": machine,
        "backend": "cpu",
        "label": "CPU only",
        "vram_gb": None,
    }

    if check_cmd("nvidia-smi"):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
            ).strip()
            if out:
                parts = [p.strip() for p in out.splitlines()[0].split(",")]
                gpu_name = parts[0]
                vram = round(float(parts[1]) / 1024, 1) if len(parts) > 1 else None
                info.update(
                    {
                        "backend": "nvidia",
                        "label": f"NVIDIA {gpu_name}" + (f" ({vram} GB)" if vram else ""),
                        "vram_gb": vram,
                    }
                )
                return info
        except Exception:
            pass

    if system == "Darwin" and machine == "arm64":
        info.update({"backend": "mps", "label": "Apple Silicon (MPS)"})
        return info

    return info


def get_torch_runtime_status() -> tuple[bool, str]:
    try:
        import torch

        if torch.cuda.is_available():
            return True, f"[green]CUDA active[/green] ({torch.cuda.get_device_name(0)})"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return True, "[green]MPS active[/green] (Apple Silicon)"
        return False, "[yellow]CPU only[/yellow]"
    except ImportError:
        return False, "[red]Missing[/red]"
    except Exception as e:
        return False, f"[red]Error:[/red] {e}"


def gather_status() -> dict:
    py_ok = sys.version_info >= (3, 10)
    in_env, env_label = is_in_venv()
    ffmpeg_ok = check_cmd("ffmpeg")
    torch_ok, torch_ver = get_pkg_version("torch")
    f5_ok, f5_ver = get_pkg_version("f5-tts")
    gradio_ok = check_cmd("f5-tts_infer-gradio")
    cli_ok = check_cmd("f5-tts_infer-cli")
    hw = detect_hardware()
    disk_gb = get_free_disk_gb(APP_DIR)
    gpu_ready, gpu_msg = get_torch_runtime_status()

    return {
        "py_ok": py_ok,
        "py_ver": platform.python_version(),
        "in_env": in_env,
        "env_label": env_label,
        "ffmpeg_ok": ffmpeg_ok,
        "torch_ok": torch_ok,
        "torch_ver": torch_ver,
        "f5_ok": f5_ok,
        "f5_ver": f5_ver,
        "gradio_ok": gradio_ok,
        "cli_ok": cli_ok,
        "hw": hw,
        "disk_gb": disk_gb,
        "gpu_ready": gpu_ready,
        "gpu_msg": gpu_msg,
    }


def render_dashboard(st: dict) -> None:
    console.clear()
    header = Text()
    header.append("F5-TTS STUDIO", style="bold cyan")
    header.append("  •  Voice Cloning Manager\n", style="white")
    header.append(f"OS: {st['hw']['os']} ({st['hw']['arch']})  |  Free disk: {st['disk_gb']:.1f} GB", style="dim")

    console.print(Panel(header, box=box.ROUNDED, border_style="cyan"))

    table = Table(box=box.SIMPLE_HEAVY, show_header=True, header_style="bold magenta", expand=True)
    table.add_column("Component", style="bold", width=18)
    table.add_column("Status", width=12)
    table.add_column("Details")

    table.add_row(
        "Python",
        "[green]OK[/green]" if st["py_ok"] else "[red]OUTDATED[/red]",
        f"{st['py_ver']} — {st['env_label']}",
    )
    table.add_row("Hardware", "[cyan]INFO[/cyan]", st["hw"]["label"])
    table.add_row(
        "FFmpeg",
        "[green]OK[/green]" if st["ffmpeg_ok"] else "[red]MISSING[/red]",
        shutil.which("ffmpeg") or "Required for audio decoding",
    )
    table.add_row(
        "PyTorch",
        "[green]OK[/green]" if st["torch_ok"] else "[red]MISSING[/red]",
        f"v{st['torch_ver']} — {st['gpu_msg']}" if st["torch_ok"] else "Not installed",
    )
    table.add_row(
        "F5-TTS",
        "[green]OK[/green]" if st["f5_ok"] else "[red]MISSING[/red]",
        f"v{st['f5_ver']}" if st["f5_ok"] else "Not installed",
    )
    table.add_row(
        "CLI / WebUI",
        "[green]OK[/green]" if (st["gradio_ok"] and st["cli_ok"]) else "[yellow]PARTIAL[/yellow]",
        f"Gradio: {'yes' if st['gradio_ok'] else 'no'}  |  CLI: {'yes' if st['cli_ok'] else 'no'}",
    )

    console.print(table)


def run_cmd(cmd: list[str], title: str) -> bool:
    console.print(Panel(f"[bold yellow]{title}[/bold yellow]\n[dim]{' '.join(cmd)}[/dim]", border_style="yellow"))
    try:
        subprocess.check_call(cmd)
        console.print("[bold green]Done.[/bold green]\n")
        return True
    except subprocess.CalledProcessError as e:
        console.print(f"[bold red]Error (exit code {e.returncode}).[/bold red]\n")
        return False
    except FileNotFoundError:
        console.print(f"[bold red]Command not found:[/bold red] {cmd[0]}\n")
        return False


def open_folder(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    try:
        if platform.system() == "Windows":
            os.startfile(str(path))
        elif platform.system() == "Darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])
    except Exception as e:
        console.print(f"[yellow]Could not open folder: {e}[/yellow]")


def clean_path_input(raw: str) -> str:
    return raw.strip().strip('"').strip("'")


def action_install(st: dict) -> None:
    console.print("\n[bold cyan]── Setup / Repair Dependencies ──[/bold cyan]\n")

    if not st["in_env"]:
        console.print("[yellow]Tip:[/yellow] A dedicated Conda or venv environment is recommended.\n")

    if not st["ffmpeg_ok"]:
        console.print("[red]FFmpeg not found in PATH.[/red]")
        if st["hw"]["os"] == "Windows":
            console.print("  • winget install Gyan.FFmpeg")
        elif st["hw"]["os"] == "Darwin":
            console.print("  • brew install ffmpeg")
        else:
            console.print("  • sudo apt update && sudo apt install ffmpeg")
        console.print("  • conda install -c conda-forge ffmpeg\n")
        if not Confirm.ask("Continue with pip installation anyway?", default=True):
            return

    backend = st["hw"]["backend"]
    if backend == "nvidia":
        cuda_choice = Prompt.ask(
            "Select CUDA build for PyTorch",
            choices=["cu128", "cu124", "skip"],
            default="cu128",
        )
        if cuda_choice == "cu128":
            run_cmd(
                [
                    sys.executable, "-m", "pip", "install", "--upgrade",
                    "torch==2.8.0+cu128", "torchaudio==2.8.0+cu128",
                    "--extra-index-url", "https://download.pytorch.org/whl/cu128",
                ],
                "Installing PyTorch + CUDA 12.8",
            )
        elif cuda_choice == "cu124":
            run_cmd(
                [
                    sys.executable, "-m", "pip", "install", "--upgrade",
                    "torch==2.4.0+cu124", "torchaudio==2.4.0+cu124",
                    "--extra-index-url", "https://download.pytorch.org/whl/cu124",
                ],
                "Installing PyTorch + CUDA 12.4",
            )
    elif backend == "mps":
        if Confirm.ask("Install/upgrade PyTorch for Apple Silicon (MPS)?", default=True):
            run_cmd(
                [sys.executable, "-m", "pip", "install", "--upgrade", "torch", "torchaudio"],
                "Installing PyTorch (Apple Silicon)",
            )
    else:
        if Confirm.ask("Install/upgrade PyTorch (CPU)?", default=True):
            run_cmd(
                [sys.executable, "-m", "pip", "install", "--upgrade", "torch", "torchaudio"],
                "Installing PyTorch (CPU)",
            )

    if Confirm.ask("Install/upgrade f5-tts?", default=True):
        run_cmd(
            [sys.executable, "-m", "pip", "install", "--upgrade", "f5-tts"],
            "Installing F5-TTS",
        )

    ok, msg = get_torch_runtime_status()
    console.print(Panel(f"PyTorch runtime check: {msg}", border_style="green" if ok else "yellow"))


def action_gradio(st: dict, cfg: dict) -> None:
    if not st["gradio_ok"]:
        console.print("[red]'f5-tts_infer-gradio' not found. Run option 1 first.[/red]")
        return

    port = Prompt.ask("WebUI port", default=cfg.get("gradio_port", "7860"))
    cfg["gradio_port"] = port
    save_config(cfg)

    share = Confirm.ask("Enable public share link (--share)?", default=False)
    cmd = ["f5-tts_infer-gradio", "--port", port, "--host", "0.0.0.0"]
    if share:
        cmd.append("--share")

    console.print(
        Panel(
            f"[bold green]Starting F5-TTS WebUI...[/bold green]\n"
            f"Open: [bold underline]http://127.0.0.1:{port}[/bold underline]\n"
            f"[dim]Press Ctrl+C to stop.[/dim]",
            border_style="green",
        )
    )
    try:
        subprocess.call(cmd)
    except KeyboardInterrupt:
        console.print("\n[yellow]Server stopped.[/yellow]")


def action_cli_clone(st: dict, cfg: dict) -> None:
    if not st["cli_ok"]:
        console.print("[red]'f5-tts_infer-cli' not found. Run option 1 first.[/red]")
        return

    console.print("\n[bold cyan]── CLI Voice Cloning ──[/bold cyan]\n")

    default_ref = cfg.get("last_ref_audio", "")
    ref_audio = clean_path_input(
        Prompt.ask("Reference audio path (.wav/.mp3)", default=default_ref)
    )
    if not ref_audio or not os.path.isfile(ref_audio):
        console.print(f"[red]File not found: {ref_audio}[/red]")
        return

    ref_text = Prompt.ask(
        "Reference audio transcript (blank = auto-transcribe)",
        default=cfg.get("last_ref_text", ""),
    ).strip()

    mode = Prompt.ask("Input mode", choices=["text", "file"], default="text")
    if mode == "file":
        txt_path = clean_path_input(Prompt.ask("Text file path (.txt)"))
        if not os.path.isfile(txt_path):
            console.print(f"[red]File not found: {txt_path}[/red]")
            return
        gen_text = Path(txt_path).read_text(encoding="utf-8").strip()
    else:
        gen_text = Prompt.ask("Text to generate").strip()

    if not gen_text:
        console.print("[red]Text cannot be empty.[/red]")
        return

    out_dir = Path(cfg.get("output_dir", str(DEFAULT_OUTPUT_DIR)))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = f"f5_{time.strftime('%Y%m%d_%H%M%S')}.wav"

    cfg["last_ref_audio"] = ref_audio
    cfg["last_ref_text"] = ref_text
    save_config(cfg)

    cmd = [
        "f5-tts_infer-cli",
        "--model", cfg.get("last_model", "F5TTS_v1_Base"),
        "--ref_audio", ref_audio,
        "--ref_text", ref_text,
        "--gen_text", gen_text,
        "--output_dir", str(out_dir),
        "--output_file", out_file,
    ]

    if run_cmd(cmd, f"Generating {out_file}"):
        console.print(f"[bold green]Saved:[/bold green] {out_dir / out_file}")
        if Confirm.ask("Open output folder?", default=True):
            open_folder(out_dir)


def main() -> None:
    cfg = load_config()
    while True:
        st = gather_status()
        render_dashboard(st)

        ready = st["f5_ok"] and st["torch_ok"] and st["gradio_ok"]
        console.print("[bold]Menu[/bold]")
        console.print("  [cyan]1[/cyan]  Install / Repair dependencies")
        console.print("  [cyan]2[/cyan]  Launch WebUI (Gradio)")
        console.print("  [cyan]3[/cyan]  Generate via CLI")
        console.print("  [cyan]4[/cyan]  Open output folder")
        console.print("  [cyan]5[/cyan]  Refresh status")
        console.print("  [cyan]0[/cyan]  Exit\n")

        choice = Prompt.ask(
            "Select",
            choices=["0", "1", "2", "3", "4", "5"],
            default="2" if ready else "1",
        )

        if choice == "0":
            break
        elif choice == "1":
            action_install(st)
            Prompt.ask("\nPress Enter to continue", default="")
        elif choice == "2":
            action_gradio(st, cfg)
            Prompt.ask("\nPress Enter to continue", default="")
        elif choice == "3":
            action_cli_clone(st, cfg)
            Prompt.ask("\nPress Enter to continue", default="")
        elif choice == "4":
            open_folder(Path(cfg.get("output_dir", str(DEFAULT_OUTPUT_DIR))))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
