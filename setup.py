from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="hinglish-nlp-toolkit",
    version="1.0.0",
    author="Hinglish NLP Team",
    author_email="dev@hinglishnlp.org",
    description="Production-grade toolkit for Hindi-English code-mixed Natural Language Processing",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/hinglish-nlp/hinglish-toolkit",
    packages=find_packages(),
    include_package_data=True,
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Text Processing :: Linguistic",
    ],
    python_requires=">=3.8",
    install_requires=[
        "pydantic>=2.0.0",
    ],
    extras_require={
        "api": ["fastapi>=0.100.0", "uvicorn>=0.22.0", "python-multipart>=0.0.6"],
        "dev": ["pytest>=7.0.0", "scikit-learn>=1.0.0"],
        "ml": ["torch>=2.0.0", "transformers>=4.30.0", "onnxruntime>=1.15.0", "shap>=0.42.0"]
    },
    entry_points={
        "console_scripts": [
            "hinglish-cli=hinglish_toolkit.pipeline:main",
        ],
    },
)
