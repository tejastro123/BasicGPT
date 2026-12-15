from setuptools import setup, find_packages

setup(
    name="basicgpt",
    version="2.0.0",
    description="BasicGPT v2 - End-to-end GPT implementation for education and engineering",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.24.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0",
            "black>=23.0",
            "ruff>=0.1",
        ],
        "ui": [
            "gradio>=4.0",
        ],
        "datasets": [
            "datasets>=2.0",
            "huggingface_hub>=0.20",
        ],
        "visualization": [
            "matplotlib>=3.7",
            "scikit-learn>=1.3",
        ],
        "export": [
            "onnx>=1.14",
        ],
        "all": [
            "torch>=2.0.0",
            "numpy>=1.24.0",
            "gradio>=4.0",
            "datasets>=2.0",
            "huggingface_hub>=0.20",
            "matplotlib>=3.7",
            "scikit-learn>=1.3",
            "onnx>=1.14",
            "tensorboard>=2.14",
            "rich>=13.0",
        ],
    },
    author="BasicGPT",
    license="MIT",
)