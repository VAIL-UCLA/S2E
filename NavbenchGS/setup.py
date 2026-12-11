from setuptools import find_packages, setup


setup(
    name="navbench_gs",
    version="0.0.1",
    description="NavBench-GS: 3D-GS benchmark for visual navigation",
    author="VAIL-UCLA",
    url="https://github.com/VAIL-UCLA/S2E",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "huggingface_hub",
        "numpy",
        "pyyaml",
        "matplotlib",
        "torch",
    ],
)
