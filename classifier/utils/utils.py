import os


def get_project_root() -> str:
    """
    Gets the project's root directory.

    Returns
    -------
    str
        The absolute path to the project's root directory.
    """
    current_dir = os.path.abspath(os.path.dirname(__file__))
    root = os.path.abspath(os.path.join(current_dir, "..", ".."))
    return root
