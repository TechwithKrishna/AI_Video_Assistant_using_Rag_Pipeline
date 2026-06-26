import os
from pathlib import Path
import yt_dlp

DOWNLOAD_DIR = Path("downloads")
DOWNLOAD_DIR.mkdir(exist_ok=True)


class AudioProcessor:
    """Download or load audio files for transcription."""

    def __init__(self, download_dir=DOWNLOAD_DIR):
        self.download_dir = Path(download_dir)
        self.download_dir.mkdir(exist_ok=True)

    def download_youtube_audio(self, url: str) -> str:
        """Download the best available audio from YouTube."""

        ydl_opts = {
            "format": "bestaudio/best",
            "outtmpl": str(self.download_dir / "%(title)s.%(ext)s"),
            "quiet": True,
            "noplaylist": True,
        }

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            return ydl.prepare_filename(info)

    def load_local_file(self, path: str) -> str:
        """Validate a local file."""

        file_path = Path(path)

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        return str(file_path.resolve())


processor = AudioProcessor()


def process_input(source: str) -> str:
    """
    Process either a YouTube URL or a local file.

    Args:
        source: YouTube URL or local file path.

    Returns:
        Path to the downloaded or local audio file.
    """

    if source.startswith(("http://", "https://")):
        print("Detected YouTube URL.")
        print("Downloading audio...")
        audio_file = processor.download_youtube_audio(source)
    else:
        print("Detected local file.")
        audio_file = processor.load_local_file(source)

    print(f"Audio ready: {audio_file}")
    return audio_file


if __name__ == "__main__":
    source = "https://www.youtube.com/watch?v=WoaQvOSBtVs"

    audio_path = process_input(source)

    print("\nReturned File:")
    print(audio_path)