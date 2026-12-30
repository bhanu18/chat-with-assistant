"""Initialize the local Gmail encryption key without printing it or rotating it."""
from pathlib import Path

from cryptography.fernet import Fernet
from dotenv import dotenv_values, set_key
from filelock import FileLock


def initialize(env: Path):
    if not env.is_file():
        raise SystemExit("Create .env from .env.example first.")
    lock_path = env.parent / "data" / "gmail-key.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(lock_path), timeout=5):
        values = dotenv_values(env)
        if values.get("GMAIL_TOKEN_ENCRYPTION_KEY"):
            return False
        folder = Path(values.get("DATA_DIR") or "data").expanduser()
        if any((env.parent / folder / "gmail").glob("*/default.enc")):
            raise SystemExit("Encrypted connections already exist. Restore the original key.")
        set_key(env, "GMAIL_TOKEN_ENCRYPTION_KEY", Fernet.generate_key().decode(), quote_mode="never")
        return True


if __name__ == "__main__":
    created = initialize(Path(__file__).resolve().parents[1] / ".env")
    print("Gmail encryption key initialized." if created else "Existing Gmail encryption key kept.")
