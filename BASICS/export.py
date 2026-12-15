import os
from typing import Optional, Dict

import torch


def export_onnx(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    save_path: str,
    opset_version: int = 17,
    dynamic_axes: Optional[dict] = None,
) -> str:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    if dynamic_axes is None:
        dynamic_axes = {
            "input_ids": {0: "batch", 1: "sequence"},
            "logits": {0: "batch", 1: "sequence"},
        }
    torch.onnx.export(
        model,
        (input_ids,),
        save_path,
        opset_version=opset_version,
        input_names=["input_ids"],
        output_names=["logits"],
        dynamic_axes=dynamic_axes,
        do_constant_folding=True,
    )
    return save_path


def export_torchscript(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    save_path: str,
) -> str:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    model.eval()
    traced = torch.jit.trace(model, (input_ids,))
    traced.save(save_path)
    return save_path


def export_torchscript_script(
    model: torch.nn.Module,
    save_path: str,
) -> str:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    model.eval()
    scripted = torch.jit.script(model)
    scripted.save(save_path)
    return save_path


def quantize_dynamic(
    model: torch.nn.Module,
    dtype: torch.dtype = torch.qint8,
) -> torch.nn.Module:
    return torch.quantization.quantize_dynamic(
        model,
        {torch.nn.Linear},
        dtype=dtype,
    )


def quantize_static(
    model: torch.nn.Module,
    calibration_dataloader,
    device: torch.device,
    dtype: torch.dtype = torch.quint8,
) -> torch.nn.Module:
    model.eval()
    model.qconfig = torch.quantization.get_default_qconfig("fbgemm")
    torch.quantization.prepare(model, inplace=True)
    with torch.no_grad():
        for batch in calibration_dataloader:
            input_ids, targets = batch
            input_ids = input_ids.to(device)
            model(input_ids)
    quantized_model = torch.quantization.convert(model, inplace=False)
    return quantized_model


def export_model(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    config,
    save_dir: str = "./exports",
) -> Dict[str, str]:
    os.makedirs(save_dir, exist_ok=True)
    paths = {}

    if config.export_torchscript or getattr(config, "export_torchscript", False):
        ts_path = os.path.join(save_dir, "model.pt")
        export_torchscript(model, input_ids, ts_path)
        paths["torchscript"] = ts_path

    if config.export_onnx or getattr(config, "export_onnx", False):
        onnx_path = os.path.join(save_dir, "model.onnx")
        export_onnx(model, input_ids, onnx_path)
        paths["onnx"] = onnx_path

    if config.quantize_dynamic or getattr(config, "quantize_dynamic", False):
        q_path = os.path.join(save_dir, "model_quantized.pt")
        q_model = quantize_dynamic(model)
        torch.save(q_model.state_dict(), q_path)
        paths["quantized_dynamic"] = q_path

    return paths