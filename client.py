import os
import time

import requests
from pathlib import Path
from typing import List, Dict


class NeuTTSClient:
    def __init__(self, base_url: str = "http://localhost:8880"):
        self.base = base_url.rstrip("/")
        self.s = requests.Session()

    # -----------------------------
    # Health
    # -----------------------------
    def health(self) -> Dict:
        r = self.s.get(f"{self.base}/health")
        r.raise_for_status()
        return r.json()

    # -----------------------------
    # Voices
    # -----------------------------
    def list_voices(self) -> List[str]:
        r = self.s.get(f"{self.base}/v1/voices")
        r.raise_for_status()
        return r.json()["voices"]

    def save_voice(self, keyword: str, wav_path: str, text: str, overwrite: bool = False) -> Dict:
        with open(wav_path, "rb") as f:
            files = {"ref_audio": ("ref.wav", f, "audio/wav")}
            data = {
                "keyword": keyword,
                "ref_text": text,
                "overwrite": str(overwrite).lower(),
            }

            r = self.s.post(f"{self.base}/v1/voices/save", data=data, files=files)

        r.raise_for_status()
        return r.json()

    def delete_voice(self, keyword: str) -> Dict:
        r = self.s.delete(f"{self.base}/v1/voices/{keyword}")
        r.raise_for_status()
        return r.json()

    # -----------------------------
    # TTS
    # -----------------------------
    def tts(
            self,
            keyword: str,
            text: str,
            out_wav: str,
            normalize: bool = True,
    ) -> str:
        """
        Generate audio and download locally.
        Returns saved file path.
        """
        params = {
            "keyword": keyword,
            "text": text,
            "store": "true",
            "normalize": str(normalize).lower(),
        }

        r = self.s.post(f"{self.base}/v1/tts", params=params)
        r.raise_for_status()

        info = r.json()
        download_url = info["download_url"]

        return self._download(download_url, out_wav)

    # -----------------------------
    # Internal download helper
    # -----------------------------
    def _download(self, url: str, out_path: str) -> str:
        full = url if url.startswith("http") else f"{self.base}{url}"
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)

        with self.s.get(full, stream=True) as r:
            r.raise_for_status()
            with open(out_path, "wb") as f:
                for chunk in r.iter_content(8192):
                    f.write(chunk)

        return out_path


tts = NeuTTSClient("http://192.168.1.40:8880")
ref_text = open("samples/trump.txt").read()
tts.save_voice("obama", "samples/obama.wav", ref_text)
s_time = time.time()
res = tts.tts(
    keyword="obama",
    text="What is this is a fundamental English phrase used to identify a single object that is near the speaker, often used in learning contexts to ask about items like books, chairs, or tools. It is frequently used to learn vocabulary for classroom, home, or everyday objects. ",
    out_wav="output.wav"
)
os.system(r".\output.wav")
print(res)
print(time.time() - s_time)
