from setuptools import setup, find_packages

setup(
    name="flex_kv",
    version="0.1.0",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
)
