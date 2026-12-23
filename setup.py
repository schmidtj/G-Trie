from setuptools import setup

with open("README.md") as file:
    long_description = file.read()

setup(
    name="GTrie",
    version="0.1.0",
    description="A python implementation of G-Trie",
    long_description=long_description,
    author="Jeffrey Schmidt",
    author_email="jschmid1@binghamton.edu",
    license="BSD",
    url="https://github.com/schmidtj/G-Trie",
    python_requires=">=3.12",
    install_requires=["networkx>=3.7,<4"],
    extras_require={"test": ["nose2", "pycodestyle"]},
    packages=["GTrie"],
)
