from pathlib import Path
import httpx

CORPUS_URLS: dict[str, str] = {
    "nist_ai_100_1.pdf": "https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf",
    "nist_ai_600_1.pdf": "https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf",
    "nist_ai_100_2_e2025.pdf": "https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-2e2025.pdf",
    "owasp_llm_top10_2025.pdf": "https://owasp.github.io/www-project-top-10-for-large-language-model-applications/assets/PDF/OWASP-Top-10-for-LLMs-v2025.pdf",
    "ncsc_secure_ai_guidelines.pdf": "https://www.ncsc.gov.uk/files/Guidelines-for-secure-AI-system-development.pdf",
    "lewis_2020_rag.pdf": "https://arxiv.org/pdf/2005.11401.pdf",
}

RAW_DIR = Path("data/raw")


def download_all() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "hybrid-rag-portfolio-downloader/1.0"}

    with httpx.Client(follow_redirects=True, timeout=60.0, headers=headers) as client:
        for filename, url in CORPUS_URLS.items():
            dest = RAW_DIR / filename
            if dest.exists() and dest.stat().st_size > 10_000:
                print(f"[SKIP] {filename} already exists ({dest.stat().st_size:,} bytes)")
                continue

            print(f"[GET ] {filename} ...")
            resp = client.get(url)
            resp.raise_for_status()

            if not resp.content.startswith(b"%PDF"):
                raise ValueError(f"{filename} did not return a valid PDF from {url}")

            dest.write_bytes(resp.content)
            print(f"[DONE] {filename} ({len(resp.content):,} bytes)")


if __name__ == "__main__":
    download_all()