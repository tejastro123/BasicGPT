from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
STATIC = ROOT / "static"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from gpt_style import ByteTokenizer, GPTConfig, GPTModel  # noqa: E402


class ChatRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=12000)
    max_new_tokens: int = Field(default=200, ge=1, le=1024)
    temperature: float = Field(default=0.8, gt=0.0, le=3.0)
    top_k: int = Field(default=50, ge=0, le=256)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)


class Server:
    def __init__(self, checkpoint: str | None, device_name: str = "auto"):
        self.device = self._resolve_device(device_name)
        self.tokenizer = ByteTokenizer()
        self.checkpoint = checkpoint
        self.model: GPTModel
        self.step: int | None = None
        self.model_name = "Unloaded"
        self._load()

    @staticmethod
    def _resolve_device(name: str) -> torch.device:
        if name == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(name)

    def _load(self) -> None:
        if self.checkpoint:
            path = Path(self.checkpoint).expanduser().resolve()
            if not path.exists():
                raise FileNotFoundError(f"Checkpoint not found: {path}")
            payload = torch.load(path, map_location=self.device, weights_only=False)
            cfg_dict = payload.get("config") or payload.get("model_config")
            if cfg_dict is None:
                raise ValueError("Checkpoint does not contain a model config")
            cfg = GPTConfig(**cfg_dict)
            self.model = GPTModel(cfg).to(self.device)
            self.model.load_state_dict(payload["model"], strict=True)
            self.step = payload.get("step")
            self.model_name = path.name
        else:
            # Small interactive default. It is untrained until a checkpoint is supplied.
            cfg = GPTConfig(
                max_seq_len=256,
                d_model=192,
                n_layers=4,
                n_heads=6,
                n_kv_heads=2,
            )
            self.model = GPTModel(cfg).to(self.device)
            self.model_name = "random-small-gpt"
        self.model.eval()

    def chat(self, req: ChatRequest) -> str:
        ids = self.tokenizer.encode(req.prompt)
        if not ids:
            raise ValueError("Prompt encoded to an empty token sequence")
        input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        with torch.inference_mode():
            output = self.model.generate(
                input_ids,
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature,
                top_k=None if req.top_k == 0 else req.top_k,
                top_p=req.top_p,
            )
        text = self.tokenizer.decode(output[0].tolist())
        # Return only newly generated text when possible.
        prefix = req.prompt
        if text.startswith(prefix):
            return text[len(prefix):]
        return text


def create_app(server: Server) -> FastAPI:
    app = FastAPI(title="GPT Style Web App", version="1.0.0")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/static/{path:path}")
    async def static_files(path: str) -> FileResponse:
        target = (STATIC / path).resolve()
        if STATIC not in target.parents and target != STATIC:
            raise HTTPException(status_code=404, detail="Not found")
        if not target.exists():
            raise HTTPException(status_code=404, detail="Not found")
        return FileResponse(target)

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        cfg = server.model.cfg
        return {
            "status": "ok",
            "device": str(server.device),
            "model": server.model_name,
            "checkpoint_step": server.step,
            "parameters": sum(p.numel() for p in server.model.parameters()),
            "context_length": cfg.max_seq_len,
            "layers": cfg.n_layers,
            "d_model": cfg.d_model,
            "heads": cfg.n_heads,
            "kv_heads": cfg.n_kv_heads,
        }

    @app.post("/api/chat")
    async def chat(req: ChatRequest) -> dict[str, Any]:
        try:
            generated = server.chat(req)
            return {"text": generated}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/reload")
    async def reload_model() -> dict[str, Any]:
        try:
            server._load()
            return {"ok": True, "model": server.model_name, "device": str(server.device)}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Web UI for gpt_style_transformer.py")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    server = Server(args.checkpoint, args.device)
    app = create_app(server)

    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
