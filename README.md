# Introduction

TODO: Give a short introduction of your project. Let this section explain the objectives or the motivation behind this project.

# Getting Started

TODO: Guide users through getting your code up and running on their own system. In this section you can talk about:

## Instalation process

To run this project as a developer is highly recommended the use of poetry as package manager, but to run pythorc with poetry some adjustments are required:

- Install Nvidia cuda toolkit (Linux)

```
$ sudo apt-get install nvidia-cuda-toolkit nvidia-cuda-toolkit-gcc
```

- Activate the virtual environment and install dependencies

```
$ poetry shell && poetry install
```

- Install with pip (remember is crucial that the poetry venv is activated)

```
$ pip3 install "transformers[torch]"
```

2. Software dependencies
3. Latest releases
4. API references

# Build and Test

TODO: Describe and show how to build your code and run the tests.

# Contribute

TODO: Explain how other users and developers can contribute to make your code better.

If you want to learn more about creating good readme files then refer the following [guidelines](https://docs.microsoft.com/en-us/azure/devops/repos/git/create-a-readme?view=azure-devops). You can also seek inspiration from the below readme files:

- [ASP.NET Core](https://github.com/aspnet/Home)
- [Visual Studio Code](https://github.com/Microsoft/vscode)
- [Chakra Core](https://github.com/Microsoft/ChakraCore)
