from setuptools import setup, find_packages

setup(
    name="visitrack",
    version="1.0.0",
    description="Browser-based face-recognition attendance system",
    author="VisiTrack Team",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.1.0",
        "torchvision>=0.16.0",
        "facenet-pytorch>=2.5.3",
        "Pillow>=10.0.0",
        "numpy>=1.24.0",
        "tqdm>=4.66.0",
        "gradio>=4.20.0",
    ],
    entry_points={
        "console_scripts": [
            "visitrack=app:main",
            "visitrack-train=core.trainer:main",
        ]
    },
)
